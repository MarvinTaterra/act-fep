# Using ACT

There are three ways into ACT, depending on how much of the setup you want it to handle. Each calculation runs one or two legs, where a leg transforms ligand A into ligand B in a single environment.

| You have | Call | You get |
|---|---|---|
| two ligands as SMILES or molecules | `run_rhfe` | relative hydration free energy from a vacuum and a water leg |
| a protein and two posed ligands | `run_rbfe` | relative binding free energy from a complex and a water leg |
| a prepared OpenMM system | `run_relative_leg` | the free energy of that one leg |

All three end in the same function, so the sampling options are identical everywhere. Collect them in a dictionary called `act_kwargs`. `run_relative_leg` takes `act_kwargs` as its own argument, while `run_rhfe` and `run_rbfe` take it inside `leg_kwargs` next to `platform`, as in the examples below.

## Hydration free energies

```python
from act import run_rhfe

result = run_rhfe("Cc1ccccc1", "Oc1ccccc1",
                  leg_kwargs={"platform": "CUDA", "act_kwargs": {"seed": 1}})
```

Ligands can be SMILES strings or OpenFF `Molecule` objects. `run_rhfe` parametrizes both, maps their atoms, builds the hybrid and runs it in vacuum and in a water box sized to the ligand. It returns `ddG_hyd` in kJ/mol together with the two leg records under `vacuum` and `solvent`.

## Binding free energies

```python
from openff.toolkit import Molecule
from act import run_rbfe

result = run_rbfe("protein.pdb",
                  Molecule.from_file("ligand_a.sdf"),
                  Molecule.from_file("ligand_b.sdf"),
                  run=True,
                  leg_kwargs={"platform": "CUDA", "act_kwargs": {"seed": 1}})
```

Both ligands must come with their binding pose as a conformer in the coordinate frame of the protein, since ACT keeps the pose it is given. By default `run_rbfe` sets `run=False`, building the two legs and returning the alchemical systems without sampling so you can inspect what will be simulated.

Setting `temper_pocket=True` adds the side-chain χ torsions of pocket residues to the tempering coordinate of the complex leg. With `pocket_residues=["ARG45", "TYR102"]`, only the named residues are used. Without it, every residue within `pocket_cutoff_nm` of the ligand is included, which often pulls in dozens of bonds, so name the residues if you can.

For a whole set of ligands, `run_rbfe_network` plans the ligand pairs, or edges, with `plan_network`, runs `run_rbfe` on each edge and combines the results with `solve_network` and `cycle_closures`.

## Force field

`run_rhfe` and `run_rbfe` use ff19SB for the protein, OPC water and GAFF2 for the ligands, with no option to change this. A ligand that already carries partial charges keeps them. Otherwise ACT assigns AM1-BCC charges. If no AM1-BCC backend is installed it falls back to the NAGL charge model and then to Gasteiger charges, and it warns when it has to use Gasteiger.

To use another ligand force field, assemble the legs yourself using the three builders in `act.rbfe`, each of which accepts a `force_field=` argument. `_prepare_hybrid` parametrizes both ligands and builds the hybrid, `solvate_hybrid` builds the water leg, and `combine_protein_hybrid` builds the complex. Pass the same value to all three. `"ff19SB-OPC-Sage2.1"` keeps the protein and water force fields and parametrizes the ligands with OpenFF Sage 2.1, while an `act.forcefield.ForceField` object describes any other combination.

## A prepared leg

```python
from act import run_relative_leg

result = run_relative_leg(
    system,            # openmm.System with the hybrid ligand in its environment, at endpoint A
    unique_A,          # indices of the atoms that exist only in ligand A
    unique_B,          # indices of the atoms that exist only in ligand B
    morph,             # {core atom index: (charge, sigma, epsilon) at endpoint B}
    positions,         # starting coordinates
    298.15,            # temperature in K
    True,              # run. False returns the alchemical system without sampling
    platform="CUDA",
    act_kwargs={...},
)
```

`system` holds the hybrid ligand as `build_hybrid_system` makes it, placed in its water box or protein complex, with the shared core atoms at their ligand-A parameters and the unique A-only and B-only atoms included. The values in `morph` are plain numbers in elementary charges, nm and kJ/mol. The pair needs at least one unique atom. If every atom of A maps onto an atom of B there is none, and `run_relative_leg` raises a `ValueError` when it resolves the hot region. Given these inputs, `run_relative_leg` performs four steps:

- Makes the core parameters follow λ and puts the unique atoms on soft-core potentials.
- Adds a Monte Carlo barostat at `pressure_bar` if the system is periodic.
- If the box has a net charge at either end of the path, as happens for a pair with different net charge, turns one bulk ion into a co-alchemical ion whose charge varies with λ to keep the box neutral.
- Resolves the hot region, the set of atoms whose torsions are tempered, and samples the leg.

Pass `coion=<atom index>` to choose the co-alchemical ion yourself, or `coion=False` or `None` to switch it off. A box that carries the same net charge at both ends gets the same treatment, and one ion then stays neutral along the whole path.

One known defect concerns this step. An ion at atom index 0 is never used, whether you pass 0 or the automatic choice lands on it, because the code reads 0 as "off" and gives no warning. The systems ACT builds itself put water and protein first, so they are not affected. If you build your own system, keep bulk ions out of the first position and check `endpoint_charges` in the result.

## Sampling options

These options go into `act_kwargs`. The defaults come from the code and suit small test systems, while the third column gives the protocol we run for protein-ligand legs.

| Option | Default | Protocol | Meaning |
|---|---|---|---|
| `rest_min` | 0.05 | 0.1 | scale of the tempered torsion terms at full bias |
| `equil_steps` | 2000 | 250000 | unbiased warm-up MD at endpoint A before the pilot |
| `dt_ps` | 0.002 | 0.002 | time step |
| `friction` | 1.0 | 1.0 | Langevin friction in 1/ps |
| `n_md` | 250 | 250 | MD steps per sweep, the block of dynamics between energy evaluations |
| `n_sweep` | 1500 | 24000 | sweeps per walker. Total production is `n_sweep × n_walkers × n_md` steps |
| `n_walkers` | 3 | 3 | sets the production budget, raised to 3 if lower. In expanded mode this is the number of independent trajectories, called walkers. In stratified mode trajectories run per state |
| `adaptation_sweeps` | from the ladder | 2000 | length of the learning run. Left unset, takes `n_sweep / 2` limited to 400, or 20 per λ state if that is larger |
| `frozen_production` | `True` | `True` | freeze bias and weights before production |
| `production_mode` | `"expanded"` | `"stratified"` | see [method.md](method.md) |
| `stratified_replicates` | 1 | 3 | trajectories per λ state in stratified mode |
| `minimum_lambda_states` | 8 | 12, or 24 for charge changes | lower bound on the number of λ states |
| `lam_build` | 0.5 | 0.5 | λ at which the bias is built |
| `bootstrap` | 40 | 1000 | bootstrap samples for `sigma` |
| `max_retries` | 4 | 1 | attempts for the whole leg after a numerical failure, each with new velocities |
| `seed` | 0 | three different seeds per edge | random seed, explained below |

With `n_sweep = 24000`, three walkers, 250 steps and 2 fs, production runs for 36 ns per leg and the warm-up is 0.5 ns.

The actual production length can exceed what you ask for in three ways. If `n_sweep` is below 60 sweeps per λ state, ACT raises it to that floor. In stratified mode, the total is divided over the trajectories and rounded up, so production can run slightly longer than `n_sweep × n_walkers` sweeps. With a REST ladder of more than one rung, as described in [method.md](method.md), `n_sweep` is doubled.

### What the seed does

`seed` sets the starting velocities of the warm-up, the adaptation run and every production trajectory, along with the random numbers for the λ moves and the bootstrap. Each retry uses a different seed.

It does not make a run reproducible. The Langevin integrator and the barostat draw their own random numbers, and several velocity draws between stages are unseeded, so two runs with the same seed give different trajectories and slightly different numbers. To see how much a result depends on the trajectory, run several seeds and compare them.

### Thresholds of the checks

| Option | Default | Meaning |
|---|---|---|
| `minimum_physical_ess` | 0.2 | smallest allowed reweighting efficiency of a state |
| `maximum_bar_mbar_difference_kJ` | 1.0 | largest allowed BAR to MBAR difference |
| `maximum_half_drift_kJ` | 1.0 | largest allowed difference between the two halves |
| `max_production_nan_fraction` | 0.001 | fraction of skipped production sweeps above which a leg with frozen production stops |
| `maximum_pose_rmsd_nm` | `None` | largest allowed median pose RMSD. `None` leaves the pose unchecked |

### Output and diagnostics

| Option | Default | Meaning |
|---|---|---|
| `structural_stride` | 10 | sweeps between RMSD and contact measurements |
| `retain_frames` | `False` | keep the frame with the largest pose RMSD, and for every trajectory the last frame at each state it visited |
| `frame_stride` | 0 | with `retain_frames`, also keep a frame every this many sweeps |
| `contact_groups` | `None` | named contacts to track, `{"name": {"ligand": [...], "receptor": [...]}}`. The value recorded is the shortest distance between the two atom groups |
| `checkpoint_fractions` | `None` | fractions of production at which to report intermediate estimates |

ACT measures contacts only on a leg that has a protein to align on. Because the distances come from raw coordinates without periodic images, the ligand and its contact atoms must sit in the same image in the starting structure. Every completed leg returns the frame at the end of the warm-up under `retained_frames["equilibrated_endpoint"]`.

## Choosing the hot region

The hot region is the set of atoms whose torsions ACT tempers. Set it with `hot_region` in `act_kwargs`.

| Mode | Atoms |
|---|---|
| `"whole_ligand"` | the whole ligand. The default |
| `"ligand_minus_anchor"` | the ligand without the atoms listed in `anchor_atoms` and their hydrogens. The unique atoms stay hot even if you list them. An anchor that covers the whole ligand is an error |
| `"alchemical_region"` | the unique atoms, the heavy core atoms they are bonded to, any `boundary_atoms`, and their hydrogens |
| `"alchemical_plus_prest"` | the alchemical region plus the protein atoms listed in `prest_atoms` |

Start with `"whole_ligand"`. Tempering helps only where it reaches, and the slow torsion often sits in the shared scaffold rather than at the site of the change. If a ligand leaves its pose and one group anchors it, such as a fragment forming the conserved hydrogen bonds, take that group out with `"ligand_minus_anchor"`. The narrow `"alchemical_region"` can leave the ligand without any tempered torsion that matters.

The leg record stores the resolved atoms, their count and a hash under `act_hot_region`, and the number of tempered torsions under `n_tempered`.

## Stopping a lost pose early

Running a complex leg after the ligand leaves the pocket wastes time. With `contact_groups` defined, you can let the leg stop itself:

```python
act_kwargs = {
    "contact_groups": {
        "hbond_1": {"ligand": [4021], "receptor": [1310]},
        "hbond_2": {"ligand": [4025], "receptor": [988]},
        "stack":   {"ligand": [4030, 4031, 4032], "receptor": [2204, 2205, 2206]},
    },
    "pose_abort": {
        "thresholds_nm": {"hbond_1": 0.36, "hbond_2": 0.38, "stack": 0.55},
        "minimum_retained": 2,
    },
}
```

`pose_abort` must be a dictionary in this form. A contact counts as retained while the median of its distance over the last `window` measurements stays below its threshold. The leg stops when fewer than `minimum_retained` contacts are retained in `consecutive_required` checks in a row, and nothing is decided before `grace_fraction` of a trajectory has passed.

The defaults are `window=200`, `consecutive_required=3`, `grace_fraction=0.25` and `minimum_retained=3`. Here `window` counts measurements within one production trajectory, taken once every `structural_stride` sweeps. Because trajectories in stratified mode are short, set `window` below the number of measurements one trajectory makes, or the policy never has enough data to decide.

In the bookkeeping, the count of failed checks belongs to the leg and not to one trajectory, so failed checks from different trajectories add up and one passed check anywhere resets the count. An aborted leg is not retried. `run_relative_leg` returns a record with `status: "aborted_pose_lost"`, `success: False` and the evidence under `pose_abort`, with no `dG` entry. `run_rbfe` does not handle such a record and fails with a `KeyError` when it computes the difference. If you use `pose_abort`, call `run_relative_leg` for the complex leg yourself and check `status` first.

There are no default thresholds, and that is intentional. Take them from unbiased MD of the two end states, for example the 95th percentile of each distance, because distances read from a crystal structure are tighter than room-temperature MD sustains and would stop healthy runs.

## Several GPUs

Once the bias is frozen, production trajectories are independent and can run side by side:

```python
act_kwargs = {"parallel_walkers": True, "device_indices": [0, 1, 2, 3]}
```

Each trajectory gets its own context on one of the listed devices, and as many trajectories run at once as there are devices in the list. This works in both production modes and needs `frozen_production=True`. On CUDA you have to list the devices, and leaving `device_indices` out raises an error. Without `parallel_walkers`, everything runs in sequence on one device.

## Reading a result

A leg record is a plain dictionary that can be written as JSON after converting arrays. Start with these entries:

| Key | Meaning |
|---|---|
| `dG`, `sigma` | BAR estimate and bootstrap uncertainty, kJ/mol |
| `sigma_corr` | uncertainty with blocks sized from the correlation time |
| `dG_mbar` | MBAR estimate |
| `n_states`, `lambda_grid` | the λ ladder |
| `N_k` | frames per state |
| `ess`, `ess_per_state`, `ess_argmin_state` | smallest and largest reweighting efficiencies, the profile and the worst state |
| `half_dG`, `half_drift` | estimates from the two halves and their difference |
| `sampled_overlap_matrix` | overlap between sampled states |
| `g_per_state`, `effective_frames_per_state` | statistical inefficiency and effective frames |
| `torsion_crossings` | sign changes of the cosine of one tracked ligand torsion |
| `nan_skips`, `production_nan_fraction` | sweeps skipped after a numerical failure |
| `attempts` | how often the leg was started |
| `structural_diagnostics` | core RMSD, pose RMSD and contact statistics, overall and per state |
| `adaptation_lambda_diagnostics` | coverage of the learning run, and `start_recovery` |
| `pilot_diagnostics` | what the pilot measured along λ |
| `endpoint_charges`, `counterion` | net charge at both ends and the co-alchemical ion, if any |
| `convergence` | the checks |

In `convergence`, read these entries as pass or fail: `all_states_visited`, `ess_min_at_least_0_2`, `bar_mbar_within_1_kJ`, `half_drift_within_gate`, `adaptation_coverage_complete`, `no_nan_skips`, and `pose_retained` when it is not `None`. In expanded mode, `every_walker_crossed_lambda` joins them. The key names carry the default thresholds, though each check uses the threshold you set.

The remaining entries of `convergence` are not verdicts. `lambda_mixing_required` is `True` in expanded mode, `structural_diagnostics_present` says whether RMSD data were recorded, and `pose_median_rmsd_nm` and `maximum_pose_rmsd_nm` hold the two numbers behind the pose check. `lambda_refinement_recommended` is advice. It turns `True` when the efficiency or the BAR to MBAR check failed, and the usual remedy is more λ states or a larger `rest_min`.

Among the verdicts, `no_nan_skips` turns `False` after a single skipped sweep, which a long run can have without harm, so look at `production_nan_fraction` before discarding the leg. Also watch for `dG` and `dG_mbar` agreeing to every digit, which means BAR failed and the MBAR value was used for both. [method.md](method.md) explains this fallback and why MBAR can differ slightly from BAR when the core torsions of the two ligands have different parameters.

## When a leg fails

**It stops with "consecutive NaN-flings".** Dynamics blew up 50 times in a row at one state. Check the starting structure for overlapping atoms first.

**It stops with "start recovery could not reach".** The first steps of adaptation failed and the gradual walk from λ = 0 failed too. The message lists both attempts and the λ where each broke, showing where along the path the clash appears.

**It stops with "unstable frozen production".** More than `max_production_nan_fraction` of the production sweeps were skipped.

**It stops with "free-energy estimate failed".** Neither BAR nor MBAR could be solved. The usual reason is an end state without frames, which can happen in expanded mode when no walker reaches that end.

With `max_retries` above 1, all four trigger a new attempt with fresh velocities before the error reaches you.

**The reweighting efficiency is low.** The bias pushes the system further from the real ensemble than the sampling can bridge. Raise `rest_min`, to 0.2 for example, or run longer. A narrower hot region also helps.

**BAR and MBAR disagree, or the halves drift.** The leg is not converged. More λ states help when neighbour overlap is poor, and more time helps when a slow motion is still relaxing. Compare seeds before trusting either estimate.

**The pose check fails.** Look at the retained frames (`retain_frames=True`) before changing anything. If an anchoring group moves, try `ligand_minus_anchor`.

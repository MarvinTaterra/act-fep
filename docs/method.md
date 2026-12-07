# The method

This page explains what ACT does in a single alchemical leg, the transformation of ligand A into ligand B in one environment, and why. Names in `code font` are the functions and options that implement each step, so you can read the code alongside it.

## The problem

A relative free energy calculation turns ligand A into ligand B in small steps and measures the work. The estimate is right only if every step samples the conformations that matter there. In practice, the slow motions are torsions, such as a substituent flipping, a ring rotating against the pocket or a side chain making room. Because these take far longer than the nanoseconds a λ window usually gets, the leg reports the free energy of the starting rotamer with a small error bar.

The standard cure is replica exchange with solute tempering, which scales the interactions of a chosen set of atoms, the hot region, across a ladder of replicas and lets configurations travel between them. It works, but it needs many replicas running at once, and scaling the nonbonded interactions of a bound ligand loosens the very contacts that hold the pose.

ACT keeps only the part of that idea that helps with rotamers. It scales torsion terms alone, replaces the replica ladder with an adaptive bias, and reweights every frame back to the unscaled energy function.

## The alchemical path

The ligand is a single-topology hybrid. Atoms shared by A and B form the core, while atoms present only in A or only in B are the unique atoms.

One coordinate λ between 0 and 1 drives everything (`RelativeEEFep._path`):

| λ | What changes |
|---|---|
| 0 to 0.25 | the charges of the A-only atoms go to zero |
| 0.25 to 0.75 | the A-only atoms lose their Lennard-Jones interactions and the B-only atoms gain theirs, both on a Beutler soft-core potential |
| 0.75 to 1 | the B-only atoms are charged |

The core changes across the whole range. Its charges and Lennard-Jones parameters go linearly from the A values to the B values, while its bonds, angles and torsions are mixed as energies. For each core bonded term, the code keeps both the A term and the B term and weights them with 1 − λ and λ.

In a periodic box, electrostatics use PME at every λ. Changing λ sets OpenMM global parameters on a context that stays alive, so no system is rebuilt during a run.

If A and B differ in net charge, the box charge would shift along the path. `run_relative_leg` picks the monovalent bulk ion that is farthest from the ligand and changes its charge in step, so the box stays neutral at every λ (`select_neutralizing_coion`, `add_coalchemical_counterion`). That ion must be a real ion or neutral at both ends, so a transformation that would need a doubly charged or sign-flipped ion is refused.

## The tempering coordinate

Take the proper torsion terms of the hot region, `k (1 + cos(n θ − φ))`. Scaling them all by a factor `rest_min` changes the energy by

```
s = ΔH₁ = Σ (rest_min − 1) · k · (1 + cos(n θ − φ))
```

That sum is the tempering coordinate. It is one number per configuration, it is never positive, and it is largest in magnitude when the torsions sit on their barriers. Now define a family of energy functions

```
H(γ) = H + γ · s,      0 ≤ γ ≤ 1
```

At γ = 0 this gives the real system, and at γ = 1 the selected torsion terms drop to a fraction `rest_min` of their strength. With `rest_min = 0.1`, a barrier of 20 kJ/mol becomes 2 kJ/mol.

ACT selects which torsions enter `s` once, when the system is built (`_build_tempering_cv`):

- The central bond must not be part of a ring. Ring torsions are stiff, so scaling them would only widen the range of `s` without freeing anything. Rings are detected among the atoms of the hot region. If you narrow the hot region so that it holds only part of a ring, the bonds of that part count as rotatable.
- All four atoms must be in the hot region. By default, the hot region is the whole ligand, found by following bonds from the unique atoms.
- Each central bond contributes its heavy-atom torsions, or its hydrogen torsions if it has none, as for a hydroxyl group. When the force field lists the same bond in both directions, the code treats each direction separately.
- Core torsions enter with the same weights, 1 − λ and λ, that they have in the energy, so the coordinate tracks the torsion terms switched on at the current λ.
- Side-chain χ bonds of pocket residues can be added by listing them (`hot_bonds`, or `temper_pocket` in `run_rbfe`).

Only torsion terms are scaled. Charges and Lennard-Jones parameters stay untouched, which is why the word attenuated appears in the name. The ligand keeps its full interactions with the pocket while its internal barriers come down.

## The bias

Simulating all values of γ at once forms an expanded ensemble in γ. Following Invernizzi, Piaggi and Parrinello, ACT does this with a single OPES (on-the-fly probability enhanced sampling) bias potential that depends on the configuration only through `s` (`OPESExpandedBias`):

```
V(s) = −kT · log Σ_k exp(β ΔF_k − β γ_k s)
```

The γ_k form a ladder of strengths between 0 and 1, and the ΔF_k are their free energies, which the method learns as it runs. Under this bias, the trajectory behaves as if it moved freely between all the γ_k.

The force from the bias is bounded. Because its derivative with respect to `s` is an average of the γ_k and lies between 0 and 1, the tempered torsion terms always act with a strength between `rest_min` and 1. The bias can flatten a barrier, but it cannot invert one.

A short pilot builds the ladder at equal thermodynamic length so neighbours overlap equally well (`auto_ladder`). ACT tabulates the bias on a grid in `s` and OpenMM evaluates it as part of the force field, so the MD between two updates runs at full speed on the GPU.

One bias table serves every λ state. ACT builds it at `lam_build = 0.5`, the middle of the path, where the unique atoms are soft and the rotamers move most easily.

Each frame carries the weight `exp(β V(s))`, with `s` taken at the λ where the frame was sampled. Averages taken with these weights over the frames of one state give exact averages of the real system at that state, whatever the bias looks like.

### When the coordinate moves with λ

If the core torsions of A and B have the same parameters, `s` is the same function of the coordinates at every λ. If they differ, `s` shifts slightly along the path as the core torsion weights change. On four ligand pairs, we measured a shift between the two ends of 0 to 0.7 kT for a fixed structure.

This shift has three consequences:

- The reweighted BAR estimate is not affected, because it reweights each state's frames with their own weights.
- The MBAR cross-check and the overlap matrix apply one bias value per frame across all states. They are exact when `s` does not move and approximate when it does, so a small BAR to MBAR difference on such a pair can come from this shift rather than from sampling.
- In expanded mode, the λ moves compare the unbiased energies of two states and ignore that the bias would change with the move. Stratified mode has no λ moves and stays exact.

## The λ states

A pilot run visits 28 evenly spaced λ values for about 300 MD steps each and measures the mean and variance of ∂u/∂λ, where `u` is the reduced potential energy (`pilot_grid`). The square root of that variance is the local thermodynamic length. Adding a floor of 10 % of its median everywhere keeps any part of the path from being left without states. ACT then places the states at equal length, putting more of them where the energy changes quickly, typically where atoms appear and disappear.

With M as the total length in kT, the number of states is `ceil(M / 6) + 1`, bounded below by `minimum_lambda_states` and above by 32. The integral of the mean gives a first guess for the free energy at each state.

## Adaptation

Before keeping any frames, a learning run walks over the λ states and updates two things (`ee_walk` with `adapt_bias=True, adapt_weights=True`). The OPES bias learns the ΔF_k of the tempering ladder, and the SAMS rule updates the weights of the λ states from the pilot's guess. A Wang-Landau penalty pushes the walk out of states it has visited often so that it reaches both ends. Starting in the middle of the ladder, the walk runs in sweeps, each consisting of `n_md` MD steps, and proposes a move to a neighbouring state with a Metropolis test after every sweep.

The adaptation run also stores a configuration at every λ state it visits to use as starting points for production, and it is where a bad start shows up, as described under "Start recovery" below.

None of its frames enter the free energy.

## Production

Production runs with frozen copies of the bias and the weights (`frozen_production=True`), so every frame comes from one fixed energy function as reweighting assumes.

In `stratified` mode, each λ state gets `stratified_replicates` independent trajectories that stay at their state. Each trajectory starts from the configuration stored during adaptation for that state, is minimized there and gets fresh velocities, so replicates of one state share a starting structure and differ only in their velocities. Any state that adaptation never reached starts from the warm-up frame and relaxes at λ = 0.5 first. The total number of sweeps matches expanded mode, divided across the trajectories and rounded up, and the first tenth of each trajectory is discarded.

In `expanded` mode, independent trajectories, called walkers, start spread evenly over the ladder and keep moving across the λ states using the same code as adaptation with everything frozen. Expanded mode can decorrelate faster when the walk mixes well, but it leaves gaps when it does not, which is why we run stratified mode.

After every sweep, ACT evaluates the reduced energy of the current frame at all K states and stores it with the frame's weight, which is all the estimators need.

## The estimate

The free energy of the leg comes from a chain of BAR estimates between neighbouring states, with each frame weighted by `exp(β V(s))` (`reweighted_bar`). BAR needs only neighbours to overlap and works reliably on long ladders.

The same frames enter a single MBAR problem with 2K states, made up of the K biased states that were sampled and the K unbiased target states that have no samples of their own (`reweighted_mbar`). MBAR uses overlap across all pairs of states. The two estimates should agree, and a difference larger than 1 kJ/mol is reported as a failed check.

If both end states have frames but the BAR chain cannot be solved, which happens when the root search between two states fails, the code falls back to the MBAR value and reports it as `dG`. When that happens, `dG` and `dG_mbar` are the same number and the BAR to MBAR check passes without testing anything. Two values that agree to every digit are the sign of this fallback. If an end state has no frames, both estimators fail and the leg raises an error.

The uncertainty comes from a moving-block bootstrap over each trajectory's frames, resampling correlated frames together without letting blocks cross from one trajectory into another (`bar_bootstrap_walkers`). ACT reports two block lengths. `sigma` uses a block of N^(1/3) frames, where N is the median number of frames per state, while `sigma_corr` sizes the block from the measured correlation time and is the more careful number when the two differ.

## What is checked

Each leg computes the checks below and records their verdicts under `convergence`:

- **Coverage.** Every λ state has frames, and the adaptation run visited every state.
- **Reweighting efficiency.** For each state, the effective fraction of frames after reweighting (Kish) must reach a threshold, 0.2 by default. A low value means the bias is too strong for the amount of sampling, so raise `rest_min` or run longer.
- **BAR against MBAR.** Both estimates agree within 1 kJ/mol.
- **Drift.** The estimate from the first half of every trajectory agrees with the second half within 1 kJ/mol.
- **Numerical failures.** A sweep whose dynamics blow up is skipped. ACT restores the last good frame, draws new velocities and carries on. The `no_nan_skips` check fails as soon as one sweep is skipped. If 50 sweeps in a row are skipped, or more than 0.1 % of the sweeps of a frozen production, the leg raises an error. With `max_retries` above 1, it starts again with new velocities.
- **Pose.** For a complex leg, the RMSD of the ligand core after aligning on the protein. The reference is the frame at the end of the warm-up rather than the input structure, and the check compares the median over production with `maximum_pose_rmsd_nm`. It runs only when you set that option.

Each leg also reports the overlap matrix of the sampled states, the statistical inefficiency and effective number of frames per state, how often the tracked torsion crossed, and the full λ trace of each trajectory.

These checks catch a leg that did not converge. They do not validate your starting pose, the protonation state or the force field.

## Start recovery

The adaptation walk starts in the middle of the ladder from a structure equilibrated at ligand A. At A, the B-only atoms do not interact with anything, so water or protein atoms may sit where they will appear. If the middle state lies beyond the point where those atoms become repulsive, the first MD steps fail, and retrying from the same frame fails the same way.

When that first MD attempt fails, ACT walks λ from 0 up to the start state in steps of 1/27, running 300 MD steps at each with no tempering bias, and continues from there (`_ramp_from_endpoint_a`). If that walk fails, it tries once more with half the step. If both fail, the leg raises an error, and with `max_retries` above 1 the whole leg starts again with new velocities. A leg whose first attempt succeeds never takes this path. The outcome is recorded under `adaptation_lambda_diagnostics["start_recovery"]`, which is `None` when recovery did not fire.

If you change this code, keep λ set to 0 before new velocities are drawn. OpenMM shifts fresh velocities by half a step along the current forces, and at the failed state those forces are the clash itself.

## Pocket rearrangement

Two options extend sampling beyond the ligand's own torsions, and both are off by default.

Setting `temper_pocket` in `run_rbfe`, or `hot_bonds` in `build_kwargs`, adds the χ torsions of chosen pocket side chains to the tempering coordinate so they are biased together with the ligand torsions.

`rest_atoms` in `build_kwargs`, together with `rest_ladder`, adds REST2 scaling of a separate set of atoms as a simulated-tempering ladder that the walker climbs and descends. Only frames at the unscaled rung feed the free energy. Because about half of the sweeps go to the scaled rungs, the code doubles the number of sweeps to make up for it.

## Where the cost goes

A leg runs the pilot, bias construction, adaptation and production in sequence, with production taking most of the time. It runs `n_sweep × n_walkers` sweeps of `n_md` steps, with at least 3 walkers and `n_sweep` raised to 60 sweeps per λ state if you ask for less. After each sweep, ACT evaluates the energy at all K states, which adds K energy evaluations per `n_md` MD steps.

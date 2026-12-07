# ACT: attenuated conformational tempering

ACT is a sampling method for relative free energy calculations, built on [OpenMM](https://openmm.org). It computes the free energy of turning ligand A into ligand B in water, in vacuum or in a protein pocket, while keeping the ligand's rotatable bonds moving.

The usual trouble with an alchemical leg, the transformation of A into B in one environment, is that the ligand stays in whatever rotamer it started in. If A and B prefer different rotamers, or if the pocket has to rearrange, a few nanoseconds per window are not enough and the result depends on the starting structure. ACT lowers the torsion barriers of a region of atoms you choose, called the hot region, with a bias on a single energy coordinate, and removes the effect of that bias when it computes the free energy. Nothing is heated, and there is no ladder of replicas to exchange between, so every trajectory runs on its own.

## How it works, in short

1. A hybrid ligand carries the shared core atoms of A and B together with the unique atoms present only in A or only in B. One coordinate λ takes the ligand from A to B in three stages. First, the A-only atoms lose their charges. They then disappear while the B-only atoms appear on a soft-core potential, and finally the B-only atoms gain their charges.
2. A second coordinate, the tempering coordinate, is the energy you would gain by scaling the torsion terms of the hot region down to a fraction `rest_min` of their strength. An OPES (on-the-fly probability enhanced sampling) bias on this one number lets the simulation visit everything between the real torsion barriers and the scaled ones.
3. A short pilot run measures how fast the energy changes along λ and places the λ states where they are needed.
4. An adaptation run learns the bias and the weights of the λ states, and the sampler discards its frames.
5. Production runs with the bias frozen. In stratified mode, which is the one we use, every λ state gets its own independent trajectories. ACT reweights each frame back to the unbiased ensemble and computes the free energy with BAR between neighbouring states. It also computes an MBAR estimate over all states as a cross-check.

[docs/method.md](docs/method.md) gives the equations and the reasoning behind each step.

## Install

ACT needs Python 3.10 or newer, OpenMM 8.1 or newer, NumPy, SciPy and pymbar 4. Building systems from SMILES or SDF files also needs RDKit, the OpenFF toolkit with openff-interchange, openmmforcefields and AmberTools, and protein legs that start from a PDB file or id need PDBFixer as well. All of these are available from conda-forge and listed in `environment.yml`.

Clone the repository and run this in its root directory:

```bash
conda env create -f environment.yml
conda activate act
pip install -e .
act-verify --require-cuda
```

`act-verify` prints the installed versions and opens a small CUDA context. Leave out `--require-cuda` on a machine without a GPU. We developed the code with OpenMM 8.4, NumPy 2.4, SciPy 1.17, pymbar 4.2, RDKit 2025.03 and OpenFF toolkit 0.18.

## A first run

The example script computes the relative hydration free energy of toluene and phenol. It builds the hybrid ligand, runs the vacuum and water legs, and prints both legs with their convergence checks.

```bash
python examples/rhfe_toluene_phenol.py            # full run on a GPU, about 4 ns per leg
python examples/rhfe_toluene_phenol.py --quick    # a short run to check the installation
```

The quick run takes about three minutes on a GPU. It only shows that everything is installed and wired up. Its numbers are not converged, and its own checks report that.

ACT is meant to run on a GPU. With `--platform CPU` the example still works, but the quick run took more than half an hour on eight cores when we tried it.

You can run the same calculation from Python:

```python
from act import run_rhfe

result = run_rhfe(
    "Cc1ccccc1", "Oc1ccccc1",
    leg_kwargs={
        "platform": "CUDA",
        "act_kwargs": {
            "rest_min": 0.1,
            "seed": 1,
            "production_mode": "stratified",
            "stratified_replicates": 3,
            "minimum_lambda_states": 12,
            "n_sweep": 2500,
            "equil_steps": 50000,
        },
    },
)
print(result["ddG_hyd"], "kJ/mol")
print(result["solvent"]["convergence"])
```

## Protein-ligand legs

`run_rbfe` takes a protein and two posed ligands, builds the complex and water legs, and returns the difference. The ligands must be OpenFF `Molecule` objects that already carry their binding pose as a conformer, because ACT does not dock.

```python
from openff.toolkit import Molecule
from act import run_rbfe

lig_a = Molecule.from_file("ligand_a.sdf")
lig_b = Molecule.from_file("ligand_b.sdf")
result = run_rbfe(
    "protein.pdb", lig_a, lig_b, run=True,
    leg_kwargs={"platform": "CUDA", "act_kwargs": {"rest_min": 0.1, "seed": 1,
                                                    "production_mode": "stratified",
                                                    "stratified_replicates": 3,
                                                    "maximum_pose_rmsd_nm": 0.2}},
)
print(result["ddG_bind"], "+/-", result["ddG_sigma"], "kJ/mol")
```

If you prepare your systems yourself, call `run_relative_leg` directly. It takes an OpenMM `System` containing the hybrid ligand at endpoint A, the indices of the A-only and B-only atoms, the endpoint-B parameters of the shared core atoms and the starting coordinates. [docs/usage.md](docs/usage.md) describes these inputs and every option.

## What comes back

Each leg returns a dictionary. These are the entries you will look at first:

| Key | Meaning |
|---|---|
| `dG` | free energy of the leg in kJ/mol, from reweighted BAR |
| `sigma` | its uncertainty, from a moving-block bootstrap |
| `dG_mbar` | the MBAR estimate from the same frames |
| `ess_per_state` | fraction of each state's frames that survives reweighting (reweighting efficiency) |
| `half_drift` | difference between the estimates from the first and second halves of production |
| `lambda_grid` | the λ states chosen by the pilot |
| `convergence` | the checks below as `True` or `False`, with a few of the numbers behind them |

A leg is only as good as its checks. By default, they check that the adaptation run reached every λ state, that every state was sampled in production and that the smallest reweighting efficiency is at least 0.2. They also check that BAR and MBAR agree within 1 kJ/mol, that the two halves of production agree within 1 kJ/mol, and that no sweep, a block of `n_md` MD steps followed by energy evaluation, was skipped. In expanded mode, every walker must also have travelled from one end of the λ ladder to the other. For a complex leg with `maximum_pose_rmsd_nm` set, they ask that the median RMSD of the ligand core from its position after the warm-up stayed below that value. A failed check does not stop the run. ACT still returns the estimate, and it is up to you not to use it.

## Settings that matter

Pass these options inside `act_kwargs`. The defaults are short and meant for small test systems, so set the length yourself for real work.

| Option | Default | What it does |
|---|---|---|
| `rest_min` | 0.05 | fraction to which the hot region's torsion terms are scaled at full bias. Smaller values flatten barriers further but reduce reweighting efficiency. |
| `hot_region` | `"whole_ligand"` | which atoms are tempered. See [docs/usage.md](docs/usage.md) for the other modes. |
| `n_sweep`, `n_md` | 1500, 250 | production length. A leg runs `n_sweep` sweeps of `n_md` MD steps for each walker. It has 3 walkers unless you ask for more, and it always gets at least 60 sweeps per λ state. |
| `equil_steps` | 2000 | unbiased warm-up at endpoint A before anything else |
| `adaptation_sweeps` | chosen from the ladder | length of the learning run |
| `production_mode` | `"expanded"` | `"stratified"` runs fixed trajectories at every λ state. It is the mode we use and the one the example script sets. |
| `stratified_replicates` | 1 | independent trajectories per λ state in stratified mode |
| `minimum_lambda_states` | 8 | lower bound on the number of λ states. Use more for a charge-changing pair. |
| `seed` | 0 | seeds the starting velocities, the λ moves and the bootstrap. Two runs with the same seed still differ, as described in [docs/usage.md](docs/usage.md). |

## Tests

```bash
pip install -e ".[test]"
pytest
```

The tests need no GPU and finish in about half a minute. Tests that need RDKit, the OpenFF toolkit or AmberTools are skipped when those are missing, and the GAFF2 tests also when `antechamber` is not on your `PATH`.

## What ACT is not

ACT is research code for sampling alchemical legs. `run_rbfe_network` can plan the edges of a ligand set and solve the cycle-closed free energies, but the poses, protonation states and force field remain yours to choose. The diagnostics tell you when a leg has not converged. They cannot tell you whether a converged leg started from the right binding mode. A free energy between ligands of different net charge still carries a finite-size error that the co-alchemical ion, a bulk ion whose charge changes along λ to keep the box neutral, reduces but does not remove.

## References

- M. Invernizzi, P. M. Piaggi, M. Parrinello, Unified approach to enhanced sampling, Phys. Rev. X 10, 041034 (2020). The OPES expanded-ensemble bias.
- L. Wang, R. A. Friesner, B. J. Berne, Replica exchange with solute scaling, J. Phys. Chem. B 115, 9431 (2011). The scaling of solute terms that the tempering coordinate is built from.
- Z. Tan, Optimally adjusted mixture sampling and locally weighted histogram analysis, J. Comput. Graph. Stat. 26, 54 (2017). The weights of the λ states.
- C. H. Bennett, Efficient estimation of free energy differences from Monte Carlo data, J. Comput. Phys. 22, 245 (1976).
- M. R. Shirts, J. D. Chodera, Statistically optimal analysis of samples from multiple equilibrium states, J. Chem. Phys. 129, 124105 (2008).
- T. C. Beutler et al., Avoiding singularities and numerical instabilities in free energy calculations based on molecular simulations, Chem. Phys. Lett. 222, 529 (1994).
- P. Eastman et al., OpenMM 8: molecular dynamics simulation with machine learning potentials, J. Phys. Chem. B 128, 109 (2024).

## License

MIT. See [LICENSE](LICENSE).

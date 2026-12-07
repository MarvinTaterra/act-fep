"""Relative hydration free energy of toluene -> phenol with ACT.

Builds the hybrid ligand, runs the vacuum and water legs, and prints the
difference along with each leg's convergence checks.

    python examples/rhfe_toluene_phenol.py            # full run on a GPU, about 4 ns per leg
    python examples/rhfe_toluene_phenol.py --quick    # installation check, about 3 minutes on a GPU

Building the hybrid needs RDKit, the OpenFF toolkit, openmmforcefields and
AmberTools (antechamber).
"""
import argparse
import json

from act import run_rhfe

# Entries of a leg's "convergence" record that mean pass (True) or fail (False).
CHECKS = ("all_states_visited", "ess_min_at_least_0_2", "bar_mbar_within_1_kJ",
          "half_drift_within_gate", "adaptation_coverage_complete", "no_nan_skips",
          "every_walker_crossed_lambda", "pose_retained")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--platform", default="CUDA",
                        choices=["CUDA", "OpenCL", "CPU", "Reference"])
    parser.add_argument("--quick", action="store_true",
                        help="short run that checks the installation; the numbers are not converged")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--output", help="write both leg records to this JSON file")
    args = parser.parse_args()

    act_kwargs = dict(
        rest_min=0.1,                    # scale tempered torsion barriers down to 10 % at full bias
        seed=args.seed,
        dt_ps=0.002,
        production_mode="stratified",    # fixed, independent trajectories at every lambda state
        stratified_replicates=3,
        minimum_lambda_states=12,
        n_md=250,                        # MD steps per sweep
    )
    if args.quick:
        # Values below 60 sweeps per lambda state are raised to that floor, giving the shortest run.
        act_kwargs.update(equil_steps=2000, n_md=20, n_sweep=100, adaptation_sweeps=60,
                          bootstrap=20, stratified_replicates=1)
    else:
        act_kwargs.update(equil_steps=50000, n_sweep=2500, adaptation_sweeps=400, bootstrap=200)

    result = run_rhfe("Cc1ccccc1", "Oc1ccccc1",
                      leg_kwargs={"platform": args.platform, "act_kwargs": act_kwargs})

    for name in ("vacuum", "solvent"):
        leg = result[name]
        failed = [key for key in CHECKS if leg["convergence"].get(key) is False]
        print(f"{name:8s} dG = {leg['dG']:9.3f} +/- {leg['sigma']:.3f} kJ/mol   "
              f"MBAR {leg['dG_mbar']:9.3f}   states {leg['n_states']}   "
              f"min ESS {min(leg['ess']):.2f}   failed checks: {failed or 'none'}")
    sigma = (result["vacuum"]["sigma"] ** 2 + result["solvent"]["sigma"] ** 2) ** 0.5
    print(f"ddG_hyd(toluene -> phenol) = {result['ddG_hyd']:.3f} +/- {sigma:.3f} kJ/mol "
          f"= {result['ddG_hyd'] / 4.184:.2f} kcal/mol")
    if args.output:
        with open(args.output, "w", encoding="utf-8") as handle:
            json.dump(result, handle, indent=1, default=_json_default)


def _json_default(value):
    """Arrays and other non-JSON values of a leg record."""
    tolist = getattr(value, "tolist", None)
    return tolist() if tolist is not None else repr(value)


if __name__ == "__main__":
    main()

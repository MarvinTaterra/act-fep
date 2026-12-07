"""ACT: attenuated conformational tempering for relative free-energy calculations on OpenMM.

One trajectory walks the alchemical coordinate λ as an expanded ensemble while an OPES bias on a
single tempering coordinate lowers the torsion barriers of a chosen hot region. Every frame is
reweighted to the physical ensemble, and the free energy of a leg comes from reweighted BAR with
an augmented MBAR as a cross-check.

The usual entry points:

* :func:`run_relative_leg` samples one leg of a prepared hybrid system.
* :func:`run_rhfe` and :func:`run_rbfe` build the hybrid from two ligands and run both legs.
* :class:`RelativeEEFep` and :func:`run_unified_ee` are the sampler itself.
"""
from .factory import (
    LAMBDA_ELECTROSTATICS,
    LAMBDA_STERICS,
    LAMBDA_CORE,
    AlchemicalRegion,
    AlchemicalSystem,
    RelativeAlchemicalRegion,
    create_alchemical_system,
    create_morph_system,
    create_relative_alchemical_system,
)
from .hybrid import build_hybrid_system, dummy_bonded_diagnostics
from .rest import create_rest_system, RESTState, rest_temperature_ladder
from .charge import (neutralize_with_counterion, rocklin_finite_size_correction,
                     alchemical_net_charge, net_charge_at_parameters,
                     relative_endpoint_charges, select_bulk_counterion,
                     select_neutralizing_coion)
from .mapping import (map_ligands, map_ligands_3d, map_ligands_auto,
                      map_ligands_canonical, reverse_mapping, mapping_score,
                      tanimoto, plan_network, mol_from_smiles, LigandMapping)
from .opes_expanded import OPESExpandedBias, auto_ladder
from .diagnostics import statistical_inefficiency, discrete_state_diagnostics
from .network import plan_star, plan_mst_plus, solve_network, cycle_closures
from .parametrize import parametrize_smiles, parametrize_sdf, parametrize_molecule
from .forcefield import ForceField
from .restregion import HOT_REGION_MODES, resolve_hot_region, select_pocket_chi_bonds
from .poseabort import PoseAbortPolicy, PoseLostAbort
from .unified_ee import (AlchemEEFep, RelativeEEFep, run_unified_ee, ee_walk, pilot_grid,
                         build_shared_bias, reweighted_bar, reweighted_mbar)
from .rbfe import (run_relative_leg, run_rbfe, run_rhfe, run_rbfe_network,
                   combine_protein_hybrid, solvate_hybrid, reorder_system, append_system)

__version__ = "0.1.0"

__all__ = [
    "LAMBDA_ELECTROSTATICS",
    "LAMBDA_STERICS",
    "LAMBDA_CORE",
    "AlchemicalRegion",
    "AlchemicalSystem",
    "RelativeAlchemicalRegion",
    "create_alchemical_system",
    "create_morph_system",
    "create_relative_alchemical_system",
    "build_hybrid_system",
    "dummy_bonded_diagnostics",
    "create_rest_system",
    "RESTState",
    "rest_temperature_ladder",
    "neutralize_with_counterion",
    "rocklin_finite_size_correction",
    "alchemical_net_charge",
    "net_charge_at_parameters",
    "relative_endpoint_charges",
    "select_bulk_counterion",
    "select_neutralizing_coion",
    "map_ligands",
    "map_ligands_3d",
    "map_ligands_auto",
    "map_ligands_canonical",
    "reverse_mapping",
    "mapping_score",
    "tanimoto",
    "plan_network",
    "mol_from_smiles",
    "LigandMapping",
    "OPESExpandedBias",
    "auto_ladder",
    "statistical_inefficiency",
    "discrete_state_diagnostics",
    "plan_star",
    "plan_mst_plus",
    "solve_network",
    "cycle_closures",
    "parametrize_smiles",
    "parametrize_sdf",
    "parametrize_molecule",
    "ForceField",
    "HOT_REGION_MODES",
    "resolve_hot_region",
    "select_pocket_chi_bonds",
    "PoseAbortPolicy",
    "PoseLostAbort",
    "AlchemEEFep",
    "RelativeEEFep",
    "run_unified_ee",
    "ee_walk",
    "pilot_grid",
    "build_shared_bias",
    "reweighted_bar",
    "reweighted_mbar",
    "run_relative_leg",
    "run_rbfe",
    "run_rhfe",
    "run_rbfe_network",
    "combine_protein_hybrid",
    "solvate_hybrid",
    "reorder_system",
    "append_system",
]

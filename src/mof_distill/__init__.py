"""Standalone 1B+2B MLIP self-distillation library for rigid-guest adsorption."""

from .analysis import compare_caches, sample_adsorption_sites, widom_insertion
from .config import (
    DISTILL_VERSION,
    SCHEMA_NAME,
    DistillConfig,
    FrameworkConfig,
    GridConfig,
    GuestConfig,
    HardCoreConfig,
    OneBodyConfig,
    OutputConfig,
    TargetConfig,
    TwoBodyConfig,
    config_from_dict,
    dump_config_yaml,
    load_config,
)
from .distill import (
    assign_framework_environments,
    compute_distill_cache_key,
    derive_only_1b_cache,
    distill,
    distill_from_config,
    eval_deployed_2b_lut,
    load_distill_cache,
)
from .evaluator import DistilledPotential, tricubic_periodic
from .export import export_1b_cube, export_2b_csv
from .guests import PRESET_GUESTS, GuestSite, GuestSpec, load_guest, make_distilled_guest_spec
from .hard_core import (
    HardCoreRule,
    check_mol_fw_hard_core,
    check_pair_gg_hard_core,
    check_state_hard_core,
    mic_delta_cart_exact,
    mic_min_r2_frac_exact,
)
from .targets import ASECalculatorTarget, BatchTarget, FastMaceD3Target, build_target_from_config

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "DISTILL_VERSION",
    "SCHEMA_NAME",
    "FrameworkConfig",
    "GuestConfig",
    "HardCoreConfig",
    "OneBodyConfig",
    "TwoBodyConfig",
    "GridConfig",
    "TargetConfig",
    "OutputConfig",
    "DistillConfig",
    "config_from_dict",
    "dump_config_yaml",
    "load_config",
    "GuestSite",
    "GuestSpec",
    "PRESET_GUESTS",
    "load_guest",
    "make_distilled_guest_spec",
    "HardCoreRule",
    "mic_min_r2_frac_exact",
    "mic_delta_cart_exact",
    "check_mol_fw_hard_core",
    "check_pair_gg_hard_core",
    "check_state_hard_core",
    "BatchTarget",
    "ASECalculatorTarget",
    "FastMaceD3Target",
    "build_target_from_config",
    "assign_framework_environments",
    "compute_distill_cache_key",
    "eval_deployed_2b_lut",
    "load_distill_cache",
    "distill",
    "distill_from_config",
    "derive_only_1b_cache",
    "tricubic_periodic",
    "DistilledPotential",
    "export_2b_csv",
    "export_1b_cube",
    "widom_insertion",
    "sample_adsorption_sites",
    "compare_caches",
]

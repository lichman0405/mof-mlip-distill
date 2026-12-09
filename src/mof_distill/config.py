"""Typed YAML configuration for standalone 1B+2B MLIP distillation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import yaml

DISTILL_VERSION = "v1.4"
SCHEMA_NAME = "mof_mlip_distill.cache.v1"

DEFAULT_MU_CENTERS_A: Tuple[float, ...] = (
    1.75, 1.98, 2.22, 2.46, 2.72, 3.00, 3.32,
    3.68, 4.08, 4.52, 5.00, 5.55, 6.15,
)


@dataclass
class FrameworkConfig:
    """Periodic framework CIF input and supercell specification."""

    cif_path: str = ""
    supercell: Union[str, Tuple[int, int, int]] = "auto"
    auto_min_r_cut_gg_A: float = 6.5
    use_cif_charges_for_sampling: bool = False


@dataclass
class GuestConfig:
    """Rigid guest specification: preset name, external YAML/JSON path, or inline mapping."""

    preset: str = "co2"
    file: str = ""
    inline: Optional[Dict[str, Any]] = None


@dataclass
class HardCoreConfig:
    """Continuous-coordinate periodic hard-core cutoffs (Angstrom). Virtual sites (Z <= 0) excluded."""

    name: str = "unified_continuous_mic_v1"
    fw_h_A: float = 1.20
    fw_heavy_A: float = 1.48
    gg_A: float = 0.50
    virtual_sites_excluded: bool = True
    continuous_mic: bool = True

    def to_rule_dict(self) -> Dict[str, Any]:
        return {
            "name": str(self.name),
            "fw_h_A": float(self.fw_h_A),
            "fw_heavy_A": float(self.fw_heavy_A),
            "gg_A": float(self.gg_A),
            "virtual_sites_excluded": bool(self.virtual_sites_excluded),
            "continuous_mic": bool(self.continuous_mic),
        }


@dataclass
class OneBodyConfig:
    """One-body (guest-framework) sampling, radial/Ewald basis, and constrained regression parameters."""

    n_samples: int = 1200
    pool_multiplier: int = 14
    min_pool: int = 10000
    near_anchor_fraction: float = 0.50
    near_radius_bounds_A: Tuple[float, float] = (1.85, 4.10)
    d_clash_h_A: float = 1.65
    d_clash_heavy_A: float = 1.78
    d_max_A: float = 12.0
    shell_bounds_A: Tuple[float, float] = (2.75, 3.85)
    shell_fractions: Tuple[float, float] = (0.45, 0.35)
    max_energy_K: float = 1.5e4
    r_cut_A: float = 8.0
    r_on_A: float = 6.5
    ewald_alpha: float = 0.30
    k_max: float = 2.0
    mu_centers_A: Tuple[float, ...] = DEFAULT_MU_CENTERS_A
    sigma_rbf_A: float = 0.34
    core_ref_A: float = 2.20
    core_min_r_A: float = 1.25
    core_lb: float = 25.0
    core_ub: float = 5.0e4
    core_reg: float = 1.0e-4
    q_mode_bound: float = 5.0
    q_mode_reg: float = 2.0e2
    val_fraction: float = 0.15
    grid_clip_K: Tuple[float, float] = (-2.0e4, 8.0e4)


@dataclass
class TwoBodyConfig:
    """Two-body (pore-confined guest-guest) sampling, scaling bounds, residual LUT, and optional CV."""

    enabled: bool = True
    n_samples: int = 192
    max_attempts_multiplier: int = 40
    min_attempts: int = 4000
    max_monomer_energy_kJ_mol: float = 15.0
    min_com_dist_A: float = 2.60
    min_atom_dist_A: float = 2.30
    max_energy_K: float = 1.5e4
    r_cut_max_A: float = 11.0
    min_image_fraction: float = 0.48
    min_recommended_r_cut_A: float = 4.5
    strict_supercell: bool = False
    dsf_alpha: float = 0.20
    lut_r_min_A: float = 2.0
    lut_bins: int = 128
    lut_inner_zero_A: float = 2.75
    lut_inner_taper_A: float = 0.45
    n_rbf: int = 7
    s_lj_bounds: Tuple[float, float] = (0.65, 1.50)
    s_q2_bounds: Tuple[float, float] = (0.50, 1.50)
    rbf_weight_bounds: Tuple[float, float] = (-350.0, 350.0)
    lut_clip_K: float = 400.0
    reg_scale: float = 2.0e3
    reg_rbf: float = 10.0
    val_fraction: float = 0.20
    cv_folds: int = 0


@dataclass
class GridConfig:
    """3D periodic unit-cell grid sizing parameters."""

    spacing_A: float = 0.11
    dims: Optional[Tuple[int, int, int]] = None
    min_grid_dim: int = 32
    max_grid_dim: int = 256
    multiple_of: int = 8
    warn_spacing_A: float = 0.13
    slice_pts: int = 500_000


@dataclass
class TargetConfig:
    """Energy evaluator backend selection (used by CLI and distill_from_config)."""

    backend: str = "mace"  # "mace" or "ase"
    model: str = "medium"
    device: str = "auto"   # "auto", "cuda", "cuda:0", "cpu"
    dtype: str = "float32"
    dispersion: bool = True
    dispersion_xc: str = "pbe"
    mace_chunk: Optional[int] = None
    weights_only_compat: bool = False
    # For backend == "ase": dotted callable path "pkg.module:ClassName" and kwargs
    ase_factory: str = ""
    ase_kwargs: Dict[str, Any] = field(default_factory=dict)
    isolated_box_A: float = 30.0
    model_sha256: Optional[str] = None


@dataclass
class OutputConfig:
    """Cache directory, verbosity, and optional extra exports."""

    cache_dir: str = "distill_cache"
    force_recompute: bool = False
    verbose: bool = True
    export_2b_csv: str = ""
    export_cube_dir: str = ""
    export_cube_unit: str = "kJ/mol"


@dataclass
class DistillConfig:
    """Complete configuration object for 1B+2B MLIP distillation."""

    seed: int = 20260001
    framework: FrameworkConfig = field(default_factory=FrameworkConfig)
    guest: GuestConfig = field(default_factory=GuestConfig)
    hard_core: HardCoreConfig = field(default_factory=HardCoreConfig)
    one_body: OneBodyConfig = field(default_factory=OneBodyConfig)
    two_body: TwoBodyConfig = field(default_factory=TwoBodyConfig)
    grid: GridConfig = field(default_factory=GridConfig)
    target: TargetConfig = field(default_factory=TargetConfig)
    output: OutputConfig = field(default_factory=OutputConfig)

    def validate(self) -> None:
        if self.hard_core.fw_h_A < 0.0 or self.hard_core.fw_heavy_A < 0.0 or self.hard_core.gg_A < 0.0:
            raise ValueError("hard_core radii must be non-negative.")

        ob = self.one_body
        if ob.n_samples < 8:
            raise ValueError("one_body.n_samples must be >= 8.")
        if not (0.0 < ob.r_on_A < ob.r_cut_A):
            raise ValueError(f"Require 0 < one_body.r_on_A ({ob.r_on_A}) < one_body.r_cut_A ({ob.r_cut_A}).")
        if ob.sigma_rbf_A <= 0.0:
            raise ValueError("one_body.sigma_rbf_A must be > 0.")
        if len(ob.mu_centers_A) < 1:
            raise ValueError("one_body.mu_centers_A must be non-empty.")
        if ob.near_radius_bounds_A[0] >= ob.near_radius_bounds_A[1]:
            raise ValueError("one_body.near_radius_bounds_A must satisfy low < high.")
        if ob.shell_bounds_A[0] >= ob.shell_bounds_A[1]:
            raise ValueError("one_body.shell_bounds_A must satisfy r1 < r2.")
        if ob.shell_fractions[0] < 0.0 or ob.shell_fractions[1] < 0.0 or sum(ob.shell_fractions) > 1.0:
            raise ValueError("one_body.shell_fractions must be non-negative and sum to <= 1.0.")
        if ob.grid_clip_K[0] >= ob.grid_clip_K[1]:
            raise ValueError("one_body.grid_clip_K must satisfy low < high.")
        if not (0.0 < ob.val_fraction < 0.5):
            raise ValueError("one_body.val_fraction must lie in (0, 0.5).")

        tb = self.two_body
        if tb.n_samples < 0:
            raise ValueError("two_body.n_samples must be >= 0.")
        if tb.lut_bins < 2:
            raise ValueError("two_body.lut_bins must be >= 2.")
        if tb.n_rbf < 1:
            raise ValueError("two_body.n_rbf must be >= 1.")
        if tb.s_lj_bounds[0] > tb.s_lj_bounds[1]:
            raise ValueError("two_body.s_lj_bounds must satisfy low <= high.")
        if tb.s_q2_bounds[0] < 0.0 or tb.s_q2_bounds[0] > tb.s_q2_bounds[1]:
            raise ValueError("two_body.s_q2_bounds must satisfy 0 <= low <= high.")
        if tb.rbf_weight_bounds[0] > tb.rbf_weight_bounds[1]:
            raise ValueError("two_body.rbf_weight_bounds must satisfy low <= high.")
        if tb.lut_clip_K < 0.0:
            raise ValueError("two_body.lut_clip_K must be >= 0.")
        if tb.dsf_alpha < 0.0:
            raise ValueError("two_body.dsf_alpha must be >= 0.")
        if not (0.0 < tb.min_image_fraction <= 0.5):
            raise ValueError("two_body.min_image_fraction must lie in (0, 0.5].")
        if tb.cv_folds != 0 and tb.cv_folds < 2:
            raise ValueError("two_body.cv_folds must be 0 (disabled) or >= 2.")

        gr = self.grid
        if gr.dims is not None:
            if len(gr.dims) != 3 or any(int(d) < 4 for d in gr.dims):
                raise ValueError(f"grid.dims must be 3 integers >= 4; got {gr.dims!r}.")
        else:
            if gr.spacing_A <= 0.0:
                raise ValueError("grid.spacing_A must be > 0.")
            if gr.min_grid_dim < 4 or gr.max_grid_dim < gr.min_grid_dim:
                raise ValueError("Require 4 <= grid.min_grid_dim <= grid.max_grid_dim.")
            if gr.multiple_of < 1:
                raise ValueError("grid.multiple_of must be >= 1.")

        sc = self.framework.supercell
        if isinstance(sc, str):
            if sc.strip().lower() != "auto":
                raise ValueError(f"framework.supercell must be 'auto' or [na, nb, nc]; got {sc!r}.")
        else:
            if len(sc) != 3 or any(int(x) < 1 for x in sc):
                raise ValueError(f"framework.supercell entries must be positive integers; got {sc!r}.")

        if self.target.backend not in ("mace", "ase"):
            raise ValueError(f"target.backend must be 'mace' or 'ase'; got {self.target.backend!r}.")

    def to_dict(self) -> Dict[str, Any]:
        return _json_safe(asdict(self))

    def to_cache_payload(self) -> Dict[str, Any]:
        """Return every numerical hyperparameter that can change the distilled outputs."""
        ob = _json_safe(asdict(self.one_body))
        tb = _json_safe(asdict(self.two_body))
        # strict_supercell and min_recommended_r_cut_A only affect warnings/errors, not numeric output.
        tb.pop("strict_supercell", None)
        tb.pop("min_recommended_r_cut_A", None)
        return {
            "seed": int(self.seed),
            "use_cif_charges_for_sampling": bool(self.framework.use_cif_charges_for_sampling),
            "hard_core_rule": self.hard_core.to_rule_dict(),
            "one_body": ob,
            "two_body": tb if self.two_body.enabled else {"enabled": False, "dsf_alpha": float(self.two_body.dsf_alpha), "lut_bins": int(self.two_body.lut_bins), "lut_r_min_A": float(self.two_body.lut_r_min_A)},
            "target_backend": str(self.target.backend),
            "isolated_box_A": float(self.target.isolated_box_A),
        }


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, tuple):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, list):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, Path):
        return str(obj)
    return obj


def _parse_tuple(val: Any, length: Optional[int], cast, name: str) -> Tuple[Any, ...]:
    if not isinstance(val, (list, tuple)):
        raise ValueError(f"Config field '{name}' expects a list; got {type(val).__name__}.")
    if length is not None and len(val) != length:
        raise ValueError(f"Config field '{name}' expects {length} items; got {len(val)}.")
    return tuple(cast(x) for x in val)


def _populate_dataclass(cls, raw: Optional[Dict[str, Any]], section: str):
    if raw is None:
        return cls()
    if not isinstance(raw, dict):
        raise ValueError(f"Config section '{section}' must be a mapping; got {type(raw).__name__}.")
    valid_names = {f.name for f in fields(cls)}
    unknown = sorted(set(raw.keys()) - valid_names)
    if unknown:
        raise ValueError(
            f"Unknown key(s) in config section '{section}': {unknown}. "
            f"Allowed keys: {sorted(valid_names)}."
        )
    kwargs = dict(raw)
    if cls is FrameworkConfig and "supercell" in kwargs:
        sc = kwargs["supercell"]
        if isinstance(sc, str):
            kwargs["supercell"] = sc.strip().lower()
        else:
            kwargs["supercell"] = _parse_tuple(sc, 3, int, "framework.supercell")
    elif cls is OneBodyConfig:
        for k in ("near_radius_bounds_A", "shell_bounds_A", "shell_fractions", "grid_clip_K"):
            if k in kwargs:
                kwargs[k] = _parse_tuple(kwargs[k], 2, float, f"one_body.{k}")
        if "mu_centers_A" in kwargs:
            kwargs["mu_centers_A"] = _parse_tuple(kwargs["mu_centers_A"], None, float, "one_body.mu_centers_A")
    elif cls is TwoBodyConfig:
        for k in ("s_lj_bounds", "s_q2_bounds", "rbf_weight_bounds"):
            if k in kwargs:
                kwargs[k] = _parse_tuple(kwargs[k], 2, float, f"two_body.{k}")
    elif cls is GridConfig and kwargs.get("dims") is not None:
        kwargs["dims"] = _parse_tuple(kwargs["dims"], 3, int, "grid.dims")
    return cls(**kwargs)


def config_from_dict(data: Dict[str, Any], base_dir: Optional[Path] = None) -> DistillConfig:
    """Build and validate a DistillConfig from a nested Python dict with strict key checks."""
    if not isinstance(data, dict):
        raise ValueError(f"Top-level config must be a YAML mapping; got {type(data).__name__}.")
    allowed_top = {"seed", "framework", "guest", "hard_core", "one_body", "two_body", "grid", "target", "output"}
    unknown = sorted(set(data.keys()) - allowed_top)
    if unknown:
        raise ValueError(f"Unknown top-level config key(s): {unknown}. Allowed keys: {sorted(allowed_top)}.")

    cfg = DistillConfig(
        seed=int(data.get("seed", 20260001)),
        framework=_populate_dataclass(FrameworkConfig, data.get("framework"), "framework"),
        guest=_populate_dataclass(GuestConfig, data.get("guest"), "guest"),
        hard_core=_populate_dataclass(HardCoreConfig, data.get("hard_core"), "hard_core"),
        one_body=_populate_dataclass(OneBodyConfig, data.get("one_body"), "one_body"),
        two_body=_populate_dataclass(TwoBodyConfig, data.get("two_body"), "two_body"),
        grid=_populate_dataclass(GridConfig, data.get("grid"), "grid"),
        target=_populate_dataclass(TargetConfig, data.get("target"), "target"),
        output=_populate_dataclass(OutputConfig, data.get("output"), "output"),
    )

    if base_dir is not None:
        if cfg.framework.cif_path and not Path(cfg.framework.cif_path).is_absolute():
            cand = base_dir / cfg.framework.cif_path
            if cand.exists():
                cfg.framework.cif_path = str(cand.resolve())
        if cfg.guest.file and not Path(cfg.guest.file).is_absolute():
            cand = base_dir / cfg.guest.file
            if cand.exists():
                cfg.guest.file = str(cand.resolve())
        if cfg.target.model and not Path(cfg.target.model).is_absolute():
            cand = base_dir / cfg.target.model
            if cand.is_file():
                cfg.target.model = str(cand.resolve())

    cfg.validate()
    return cfg


def load_config(yaml_path: Union[str, Path]) -> DistillConfig:
    """Load and validate a DistillConfig from a YAML file."""
    p = Path(yaml_path)
    if not p.is_file():
        raise FileNotFoundError(f"Config YAML not found: {p}")
    raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    if raw is None:
        raw = {}
    return config_from_dict(raw, base_dir=p.parent)


def dump_config_yaml(cfg: DistillConfig) -> str:
    """Serialize a DistillConfig to readable YAML."""
    return yaml.safe_dump(cfg.to_dict(), sort_keys=False, allow_unicode=True)

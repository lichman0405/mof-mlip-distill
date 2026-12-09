# Usage Guide (CLI, YAML, Python API & Workflows)

**English** | [简体中文](usage.zh-CN.md) | [← Back to README](../README.md)

This document lists every CLI subcommand currently provided by `mof-distill`, summarizes the YAML configuration schema, and gives self-contained Python recipes for workflows that build on top of a distilled cache.

---

## 1. CLI Reference

All commands are installed under the `mof-distill` console script (or can be run via `python -m mof_distill.cli`).

| Subcommand | Purpose | Key options |
| --- | --- | --- |
| `init-config <out.yaml>` | Write a complete YAML config with default (`v1.4`) parameters | `--backend {mace,ase}` (default: `mace`) |
| `run <config.yaml>` | Distill 1B grids (+ optional 2B LUT), or reuse a matching SHA-256 cache entry | `--force` (ignore cache and recompute) |
| `inspect <cache.npz>` | Print fingerprint, cell/grid dimensions, estimated RAM, 1B/2B fit metrics, optional CV metrics, and diagnostic warnings | — |
| `export-2b <cache.npz> <out.csv>` | Export the 1D 2B COM residual LUT (`r_com_A, delta_u_K, delta_u_kJ_mol`) | — |
| `export-cube <cache.npz> <out.cube>` | Export one 1B grid channel as a Gaussian `.cube` file (coordinates and voxel vectors in Bohr) | `--channel 0`, `--unit {K,kJ/mol,eV}` (default: `kJ/mol`), `--cif <path>` (only for legacy `cuda-mof-gcmc` caches) |
| `derive-1b <cache.npz>` | Copy `grids_u_lj` verbatim and zero out 2B terms (`gg_lj_scale=1.0`, `gg_q_scale=1.0`, `gg_com_lut_K=0`) without re-running the MLIP | `--cache-dir <dir>` (default: source folder) |
| `widom <cache.npz>` | Estimate $K_H$ (dimensionless, `mol/(kg·Pa)`, `mmol/(g·bar)`) and zero-loading heat $Q_{st}^0$ (`kJ/mol`) with block-averaged SEM via Widom insertion | `-T/--temperature 298.15`, `-n/--trials 50000`, `--blocks 5`, `--seed 0`, `--batch-size 8192`, `--out-json <path>`, `--cif <path>`, `--guest <name>` |
| `sample-sites <cache.npz>` | Screen random unit-cell rigid poses and rank/export up to `top_k` distinct lowest-energy candidates (auto-numbers single-frame outputs like `.cif` or `.vasp`) | `-k/--top-k 10`, `-n/--trials 20000`, `--min-sep 1.5`, `--seed 0`, `-o/--output <path>`, `--cif <path>`, `--guest <name>` |
| `compare <cache_a.npz> <cache_b.npz>` | Compare accessible-region 1B grids (`min(U_A, U_B) <= cutoff`) and deployed 2B scaling/LUT values (`A - B`, `kJ/mol`) | `--energy-cutoff 10.0`, `--out-json <path>` |

> **Scope note:** Full finite-loading GCMC / Nested MC isotherm sampling stays outside this package; pass the generated `.npz` + `.json` cache to an external engine such as [cuda-mof-gcmc](https://github.com/lichman0405/cuda-mof-gcmc).

### Examples

```bash
# 1. Create a starter YAML file
mof-distill init-config mgmof74_co2.yaml --backend mace

# 2. Run distillation (re-running the same YAML hits disk cache immediately)
mof-distill run mgmof74_co2.yaml

# 3. Force recomputation regardless of cache
mof-distill run mgmof74_co2.yaml --force

# 4. Inspect metrics, RAM usage, CV scores, and warnings
mof-distill inspect distill_cache/distill_0123456789abcdef.npz

# 5. Export the 2B lookup table and 1B channel 0 (e.g., C in CO2) for VESTA
mof-distill export-2b distill_cache/distill_0123456789abcdef.npz lut_2b.csv
mof-distill export-cube distill_cache/distill_0123456789abcdef.npz co2_C.cube --channel 0 --unit kJ/mol

# 6. Build a matched 1B-only ablation cache at zero MLIP cost
mof-distill derive-1b distill_cache/distill_0123456789abcdef.npz

# 7. Estimate K_H and Q_st^0 at 298.15 K and save block stats to JSON
mof-distill widom distill_cache/distill_0123456789abcdef.npz -T 298.15 -n 50000 --blocks 5 --out-json widom_298K.json

# 8. Extract the 10 lowest-energy distinct binding sites (>= 1.5 A apart) for DFT relaxation
mof-distill sample-sites distill_cache/distill_0123456789abcdef.npz -k 10 -n 20000 --min-sep 1.5 -o dft_candidates.extxyz
# Single-frame extensions automatically expand to site_01.cif, site_02.cif, ...
mof-distill sample-sites distill_cache/distill_0123456789abcdef.npz -k 5 --min-sep 1.5 -o sites/site.cif

# 9. Compare two MLIPs distilled on the same structure, guest, and grid dimensions
mof-distill compare distill_cache/distill_<modelA>.npz distill_cache/distill_<modelB>.npz --energy-cutoff 10.0 --out-json diff.json
```

---

## 2. YAML Configuration Reference

Unknown keys raise a `ValueError` during loading so typos cannot silently revert to defaults. Full templates live at [configs/example_mace.yaml](../configs/example_mace.yaml) and [configs/example_ase.yaml](../configs/example_ase.yaml).

### `framework`
- `cif_path`: Path to any periodic structure readable by ASE (relative paths resolve against the YAML file's folder first).
- `supercell`: `"auto"` (default) or explicit `[na, nb, nc]`. `"auto"` picks the smallest integers satisfying `min_image_fraction * w_super >= auto_min_r_cut_gg_A`.
- `auto_min_r_cut_gg_A`: Target minimum 2B cutoff used when `supercell: auto` (default `6.5`).
- `use_cif_charges_for_sampling`: Default `false`. Only affects priority anchor selection near polar sites; the electroneutral Ewald fit never depends on CIF partial charges.

### `guest`
- `preset`: One of `co2`, `co2_epm2`, `ch4`, `n2`, `h2`, `ar`, `h2o`, `nh3`.
- `file`: Optional path to a custom guest YAML or JSON file (overrides `preset`).
- `inline`: Optional inline guest mapping with `name`, `formula`, `is_isotropic`, and `sites` (overrides `file` and `preset`).

### `hard_core`
- `fw_h_A` (`1.20`), `fw_heavy_A` (`1.48`), `gg_A` (`0.50`): Continuous-coordinate multi-image MIC hard-core radii in Angstrom. Virtual sites (`Z <= 0`) are excluded by default (`virtual_sites_excluded: true`).

### `one_body`
- `n_samples` (`1200`): Target number of stratified single-molecule configurations evaluated on the MLIP.
- `r_cut_A` (`8.0`), `r_on_A` (`6.5`): Short-range cutoff and cosine taper onset.
- `sigma_rbf_A` (`0.34`), `mu_centers_A`: Gaussian radial basis width and 13 default centers (`1.75` to `6.15 Å`).
- `ewald_alpha` (`0.30`), `k_max` (`2.0`): Periodic Ewald screening parameter and reciprocal cutoff.
- `d_clash_h_A` (`1.65`), `d_clash_heavy_A` (`1.78`), `max_energy_K` (`15000.0`): Candidate pool clash screen and high-energy filter.
- `val_fraction` (`0.15`): Hold-out fraction reported as `r2_1b`, `mae_1b_kJ_mol`, `rmse_1b_kJ_mol`, and `mae_pocket_kJ_mol` (the saved grids are refit on 100% of kept samples).
- `grid_clip_K` (`[-20000.0, 80000.0]`): Voxel clamping range keeping wall values finite for interpolation.

### `two_body`
- `enabled` (`true`): Set `false` to skip 2B sampling (equivalent to 1B-only).
- `n_samples` (`192`): Target number of pore-confined dimer evaluations (monomer energies are reused from stage 1).
- `s_lj_bounds` (`[0.65, 1.50]`), `s_q2_bounds` (`[0.50, 1.50]`): Regression bounds on `gg_lj_scale` and `gg_q_scale^2`.
- `lut_clip_K` (`400.0`), `lut_bins` (`128`), `lut_r_min_A` (`2.0`), `lut_inner_zero_A` (`2.75`): 1D COM residual lookup-table range, resolution, and clamp.
- `cv_folds` (`0`): Set `>= 2` (e.g., `5`) to run K-fold cross-validation on the deployed float32 LUT; saved under `cv_2b` in the JSON sidecar.
- `min_recommended_r_cut_A` (`4.5`), `strict_supercell` (`false`): Emits a warning (or raises if `true`) when a manual supercell produces a tight `r_cut_gg`.

### `grid`
- `spacing_A` (`0.11`): Target spacing along each unit-cell vector (rounded up to a multiple of `multiple_of: 8`).
- `dims` (`null`): Explicit `[nx, ny, nz]` override.
- `min_grid_dim` (`32`), `max_grid_dim` (`256`), `warn_spacing_A` (`0.13`): Bounds and coarse-grid RAM warning trigger.

### `target`
- `backend`: `"mace"` (`FastMaceD3Target`) or `"ase"` (`ASECalculatorTarget`).
- For `"mace"`: `model`, `device` (`"auto"`, `"cuda"`, `"cpu"`), `dtype` (`"float32"` or `"float64"`), `dispersion` (`true`), `dispersion_xc` (`"pbe"`), `mace_chunk` (`null`), `weights_only_compat` (`false`).
- For `"ase"`: `ase_factory` (`"module.path:ClassName"`), `ase_kwargs` (dict passed to the factory), `isolated_box_A` (`30.0`), optional `model` label and `model_sha256`.

### `output`
- `cache_dir` (`"distill_cache"`), `force_recompute` (`false`), `verbose` (`true`).
- `export_2b_csv` (`""`), `export_cube_dir` (`""`), `export_cube_unit` (`"kJ/mol"`): Optional automatic exports written after each run or cache hit.

---

## 3. Core Python API

### State Dictionary Format

Rigid-body states passed to `BatchTarget.eval_batch()` and `DistilledPotential` use flat NumPy arrays (length `N`) with coordinates in Angstrom and unit quaternions in `(w, x, y, z)` order:

```python
state = {
    "N": 2,
    "cx": [2.1, 6.4], "cy": [3.5, 4.0], "cz": [1.8, 5.2],
    "qw": [1.0, 1.0], "qx": [0.0, 0.0], "qy": [0.0, 0.0], "qz": [0.0, 0.0],
}
```

### `DistilledPotential` Methods

- `DistilledPotential.from_cache(npz_path, cif_path=None, guest=None)` — loads `.npz` + `.json`. Pass `cif_path` and `guest` only for legacy `cuda-mof-gcmc` caches lacking embedded geometry.
- `eval_1b(state, check_overlap=True, unit="K") -> (energy, overlap)`
- `eval_1b_points(coords, channel=0, fractional=False, unit="K") -> ndarray` — vectorized batch query on a single 1B channel.
- `eval_2b(state, check_overlap=True, unit="K") -> (energy, overlap)`
- `eval_state(state, check_overlap=True, unit="K") -> (energy, overlap)`
- `eval_ase(atoms, n_framework_atoms=None, check_overlap=True, rigidity_tol_A=0.05, unit="K") -> (energy, overlap)` — evaluates a supercell `ase.Atoms` ordered as framework atoms followed by `N` rigid guests; unwraps periodic bonds and rejects distorted molecules exceeding `rigidity_tol_A`.

Supported units: `"K"`, `"kJ/mol"`, `"eV"`.

### Analysis Functions

The three CLI analysis commands wrap public functions exported directly from `mof_distill`:

- `widom_insertion(pot_or_path, temperature_K=298.15, n_trials=50_000, n_blocks=5, seed=0, batch_size=8192, cif_path=None, guest=None) -> dict`
- `sample_adsorption_sites(pot_or_path, top_k=10, n_trials=20_000, min_sep_A=1.5, seed=0, batch_size=8192, out_path=None, cif_path=None, guest=None) -> dict`
- `compare_caches(cache_a, cache_b, energy_cutoff_kJ_mol=10.0) -> dict`

---

## 4. Python Workflow Examples

```python
from mof_distill import compare_caches, sample_adsorption_sites, widom_insertion

# Widom insertion across multiple temperatures (reusing the same 1B grid)
for T in (273.15, 298.15, 323.15):
    w = widom_insertion("distill_cache/distill_<sha16>.npz", temperature_K=T, n_trials=50_000, n_blocks=5)
    print(f"T={T:.2f} K | K_H={w['kh_mmol_g_bar']:.3e} +/- {w['kh_mmol_g_bar_sem']:.1e} mmol/(g*bar) | Q_st^0={w['qst0_kJ_mol']:.2f} kJ/mol")

# Extract top-10 distinct rigid poses separated by >= 1.5 A (each candidate holds an ASE Atoms in c['atoms'])
sites = sample_adsorption_sites(
    "distill_cache/distill_<sha16>.npz",
    top_k=10,
    n_trials=20_000,
    min_sep_A=1.5,
    out_path="dft_candidates.extxyz",
)
print(sites["written_files"], sites["candidates"][0]["u_1b_kJ_mol"])

# Compare two models distilled with identical grid.dims (differences are A - B in kJ/mol)
diff = compare_caches("distill_cache/distill_<modelA>.npz", "distill_cache/distill_<modelB>.npz", energy_cutoff_kJ_mol=10.0)
for ch in diff["channels"]:
    print(ch["channel"], ch["symbol"], ch["mae_kJ_mol"], ch["pearson_r"])
```

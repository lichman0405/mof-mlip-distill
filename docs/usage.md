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

> **What does *not* have a dedicated CLI yet?** `mof-distill` focuses on distillation, inspection, and portable export. Full GCMC / Nested MC sampling stays in an external engine (such as [cuda-mof-gcmc](https://github.com/lichman0405/cuda-mof-gcmc)). Widom insertion, low-energy DFT initial-pose extraction, and multi-MLIP grid comparison currently use the Python API—ready-to-run snippets are provided in [Section 4](#4-workflow-recipes).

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

---

## 4. Workflow Recipes

### Recipe: Widom Insertion

Compute the gravimetric Henry coefficient $K_H$ (`mol / (kg·Pa)`) and zero-loading isosteric heat of adsorption $Q_{st}^0$ (`kJ/mol`) from a distilled 1B grid:

```python
import math
import numpy as np
from ase.data import atomic_masses
from mof_distill import DistilledPotential, check_mol_fw_hard_core
from mof_distill.hard_core import quat_rotate_batch

def random_quats(rng: np.random.Generator, n: int) -> np.ndarray:
    u1 = rng.random(n)
    u2 = 2.0 * math.pi * rng.random(n)
    u3 = 2.0 * math.pi * rng.random(n)
    s1, s2 = np.sqrt(1.0 - u1), np.sqrt(u1)
    return np.stack([s2 * np.cos(u3), s1 * np.sin(u2), s1 * np.cos(u2), s2 * np.sin(u3)], axis=1)

pot = DistilledPotential.from_cache("distill_cache/distill_<sha16>.npz")
T_K = 298.15
n_trials = 50_000
rng = np.random.default_rng(0)

centers = rng.random((n_trials, 3)) @ pot.H_unit
quats = random_quats(rng, n_trials)
local_xyz = pot.guest.all_local_positions()
site_Z = pot.guest.all_atomic_numbers()
offsets = local_xyz[None, :, :] if pot.guest.is_isotropic else quat_rotate_batch(quats, local_xyz)
site_pos = centers[:, None, :] + offsets  # (n_trials, n_sites, 3)

energies_K = []
for i in range(n_trials):
    if check_mol_fw_hard_core(site_pos[i], site_Z, pot.fw_unit_frac, pot.H_unit, pot.inv_H_unit, pot.hard_core, pot.perp_unit):
        continue
    u_i = 0.0
    for s_idx, site in enumerate(pot.guest.sites):
        if site.lj_type >= 0:
            u_i += float(pot.eval_1b_points(site_pos[i, s_idx], channel=site.lj_type, unit="K"))
    energies_K.append(u_i)

u = np.asarray(energies_K, dtype=np.float64)
u_min = float(np.min(u))
w = np.exp(-(u - u_min) / T_K)
mean_boltz = float(np.sum(w)) * math.exp(-u_min / T_K) / n_trials
u_avg_K = float(np.sum(w * u) / np.sum(w))

R = 8.31446261815324
N_A = 6.02214076e23
mass_kg = sum(atomic_masses[int(z)] for z in pot.fw_unit_Z) * 1e-3 / N_A
vol_m3 = abs(float(np.linalg.det(pot.H_unit))) * 1e-30
rho_kg_m3 = mass_kg / vol_m3

kh_mol_kg_pa = mean_boltz / (rho_kg_m3 * R * T_K)
qst0_kj_mol = (T_K - u_avg_K) * R * 1e-3
print(f"K_H = {kh_mol_kg_pa:.3e} mol/(kg*Pa), Q_st^0 = {qst0_kj_mol:.2f} kJ/mol")
```

### Recipe: Rank Low-Energy Adsorption Sites

Screen random unit-cell rigid poses and write the lowest-energy distinct candidates (separated by at least `min_sep_A`) as an extended XYZ trajectory for DFT relaxation:

```python
import math
import numpy as np
from ase import Atoms
from ase.io import write as ase_write
from mof_distill import DistilledPotential, check_mol_fw_hard_core, mic_min_r2_frac_exact
from mof_distill.hard_core import quat_rotate_batch

pot = DistilledPotential.from_cache("distill_cache/distill_<sha16>.npz")
rng = np.random.default_rng(1)
n_trials, top_k, min_sep_A = 20_000, 10, 1.5

u1, u2, u3 = rng.random(n_trials), 2 * math.pi * rng.random(n_trials), 2 * math.pi * rng.random(n_trials)
quats = np.stack([np.sqrt(u1) * np.cos(u3), np.sqrt(1 - u1) * np.sin(u2), np.sqrt(1 - u1) * np.cos(u2), np.sqrt(u1) * np.sin(u3)], axis=1)
centers = rng.random((n_trials, 3)) @ pot.H_unit
local_all = pot.guest.all_local_positions()
site_Z = pot.guest.all_atomic_numbers()
site_pos = centers[:, None, :] + (local_all[None, :, :] if pot.guest.is_isotropic else quat_rotate_batch(quats, local_all))

u_all = np.zeros(n_trials, dtype=np.float64)
for s_idx, site in enumerate(pot.guest.sites):
    if site.lj_type >= 0:
        u_all += pot.eval_1b_points(site_pos[:, s_idx, :], channel=site.lj_type, unit="kJ/mol")

fw_uc = Atoms(numbers=pot.fw_unit_Z, scaled_positions=pot.fw_unit_frac, cell=pot.H_unit, pbc=True)
real_mask = site_Z > 0
guest_Z_real = site_Z[real_mask]

selected_frames = []
selected_fracs = []
for idx in np.argsort(u_all):
    if check_mol_fw_hard_core(site_pos[idx], site_Z, pot.fw_unit_frac, pot.H_unit, pot.inv_H_unit, pot.hard_core, pot.perp_unit):
        continue
    cf = centers[idx] @ pot.inv_H_unit
    if selected_fracs:
        df = np.asarray(selected_fracs) - cf[None, :]
        if np.any(mic_min_r2_frac_exact(df, pot.H_unit, min_sep_A, pot.perp_unit) < min_sep_A ** 2):
            continue
    frame = fw_uc + Atoms(numbers=guest_Z_real, positions=site_pos[idx, real_mask])
    frame.info["u_1b_kJ_mol"] = float(u_all[idx])
    selected_frames.append(frame)
    selected_fracs.append(cf)
    if len(selected_frames) >= top_k:
        break

ase_write("dft_candidates.extxyz", selected_frames)
print(f"Saved {len(selected_frames)} candidates; lowest U_1B = {selected_frames[0].info['u_1b_kJ_mol']:.2f} kJ/mol")
```

### Recipe: Compare Two Distilled MLIP Caches

When two MLIPs are distilled on the same structure, guest, and `grid.dims`, compare their accessible-region 1B grids (e.g., voxels where at least one model predicts `U <= 10 kJ/mol`) directly:

```python
import numpy as np
from mof_distill import load_distill_cache

K_TO_KJMOL = 8.31446261815324e-3
a = load_distill_cache("distill_cache/distill_<modelA>.npz")
b = load_distill_cache("distill_cache/distill_<modelB>.npz")

ga = a["grids_u_lj"].astype(np.float64) * K_TO_KJMOL
gb = b["grids_u_lj"].astype(np.float64) * K_TO_KJMOL
assert ga.shape == gb.shape, f"Grid mismatch: {ga.shape} vs {gb.shape}"

for ch in range(ga.shape[0]):
    mask = (ga[ch] <= 10.0) | (gb[ch] <= 10.0)
    diff = ga[ch][mask] - gb[ch][mask]
    print(f"ch {ch}: mean={diff.mean():+.2f}, MAE={np.abs(diff).mean():.2f}, RMSE={np.sqrt((diff**2).mean()):.2f} kJ/mol")
```

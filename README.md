# mof-mlip-distill

**English** | [简体中文](README.zh-CN.md)

[![Python >=3.9](https://img.shields.io/badge/Python-%3E%3D3.9-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![NumPy >=1.22](https://img.shields.io/badge/NumPy-%3E%3D1.22-013243?logo=numpy&logoColor=white)](https://numpy.org/)
[![SciPy >=1.9](https://img.shields.io/badge/SciPy-%3E%3D1.9-8CAAE6?logo=scipy&logoColor=white)](https://scipy.org/)
[![ASE >=3.22](https://img.shields.io/badge/ASE-%3E%3D3.22-4B8BBE)](https://wiki.fysik.dtu.dk/ase/)
[![PyTorch >=2.0](https://img.shields.io/badge/PyTorch-%3E%3D2.0-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![PyYAML >=6.0](https://img.shields.io/badge/PyYAML-%3E%3D6.0-CB171E?logo=yaml&logoColor=white)](https://pyyaml.org/)
[![mace-torch >=0.3.6 (optional)](https://img.shields.io/badge/mace--torch-%3E%3D0.3.6_(optional)-2E7D32)](https://github.com/ACEsuit/mace)
[![torch-dftd >=0.4.0 (optional)](https://img.shields.io/badge/torch--dftd-%3E%3D0.4.0_(optional)-2E7D32)](https://github.com/pfnet-research/torch-dftd)

Standalone 1B + 2B machine-learning interatomic potential (MLIP) self-distillation library extracted from [cuda-mof-gcmc](https://github.com/lichman0405/cuda-mof-gcmc). Given a rigid periodic framework (MOF, zeolite, COF, etc.) and a rigid guest molecule, it automatically builds:

1. **1B 3D host–guest energy grids**: classifies framework atoms by periodic first-shell coordination, draws stratified single-molecule poses, fits a bounded short-range radial basis plus electroneutral Ewald regression, and renders each symmetry-distinct real atom channel onto a periodic unit-cell grid `grids_u_lj` (shape `(n_chan, nz, ny, nx)`, `float32`, Kelvin).
2. **2B intermolecular residual lookup table (optional)**: reuses low-energy monomer poses inside the supercell to assemble pore-confined guest dimers, fitting a classical shifted-LJ scale `gg_lj_scale`, a DSF Coulomb scale `gg_q_scale` (bounded internally on `gg_q_scale^2`), and a 128-bin center-of-mass residual lookup table `gg_com_lut_K` (`float32`, Kelvin).

No C++ or Fortran compiler is required. Exact multi-image periodic minimum-image and hard-core overlap checks are implemented in vectorized NumPy for arbitrary orthorhombic, hexagonal (e.g., 120°), and triclinic cells, matching `cuda-mof-gcmc/include/hard_core.hpp`.

For complete CLI flags, YAML options, output fields, and runnable workflow recipes, see the documentation: **[English Usage Guide](docs/usage.md)** | **[中文使用文档](docs/usage.zh-CN.md)**.

## Use Cases and Interface Coverage

This tool bridges direct MLIP adsorption sampling (accurate, but expensive per step) and generic classical force fields like UFF/DREIDING (fast, but often unreliable on open metal sites, polar groups, or uncommon metals without bespoke charges/parameters):

| Use case | How it fits | Available today |
| --- | --- | --- |
| **Proposal potential for MLIP GCMC / Nested MC** | Generate high-probability candidate moves cheaply and reweight/accept with the exact target MLIP so the true Boltzmann distribution is preserved | CLI `run` / `derive-1b` + `.npz`/`.json` output (pair with an external engine such as `cuda-mof-gcmc`) |
| **Zero-loading Widom insertion ($K_H$, $Q_{st}^0$) & screening** | Evaluate large batches of rigid single-molecule insertions without precomputing CIF partial charges (electroneutral Ewald fits effective charges automatically) | CLI `widom` (block-averaged SEM + optional JSON output) & Python `widom_insertion()` |
| **Binding-site mapping & DFT initial guesses** | Inspect low-energy pockets in 3D (VESTA) or pre-rank distinct rigid poses before DFT relaxation instead of manual placement | CLI `export-cube` (VESTA) + `sample-sites` (`.extxyz` / numbered `.cif`) & Python `sample_adsorption_sites()` |
| **Multi-temperature / multi-pressure reuse** | Distilled potentials depend only on framework, guest, and model weights—fit once, reuse across full isotherms via SHA-256 disk caching | CLI `run` (automatic cache reuse) |
| **Side-by-side comparison across MLIPs** | Swap MACE, SevenNet, Orb, MatterSim, or fine-tuned checkpoints through the ASE wrapper to compare accessible 1B energy grids and 2B residuals | CLI `compare` (plus `inspect` / `export-2b`) & Python `compare_caches()` |
| **Fast approximate adsorption isotherms** | Feed `.npz` grids and the 2B LUT directly into a rigid-body GCMC engine for exploratory trends (reweight with the target MLIP for production accuracy) | External GCMC engine reading `.npz` + `.json` |

## Scope and Limitations

This library produces an **energy-only surrogate for rigid molecules**, intended for rigid-body Monte Carlo (GCMC / Nested MC), Widom insertion, pore binding-site scoring, and rapid screening.

- **Do not use it for molecular dynamics (MD) or gradient-based geometry optimization.** The 1B grid evaluator uses 4-point periodic Lagrange tricubic interpolation, which is $O(h^4)$-accurate for energies but has discontinuous first derivatives across voxel boundaries (and falls back to trilinear interpolation whenever any stencil value reaches `5.0e4 K` to suppress Gibbs ringing).
- **Do not use it for strongly flexible frameworks or flexible chain guests.** Breathing/gate-opening MOFs and molecules with significant conformational freedom violate the rigid-body assumption. `DistilledPotential.eval_ase()` raises a `ValueError` if any guest deviates from the rigid template by more than `0.05 Å` RMSD.
- **Do not use it for chemisorption.** Bond breaking/formation or proton transfer (e.g., reactive capture or dissociative adsorption) is outside the model's scope.
- The 2B table is a 1D isotropic correction in center-of-mass distance meant to capture average pore-mediated screening and dispersion residuals, not explicit anisotropic many-body interactions.

## Installation

Core installation (depends only on `numpy`, `scipy`, `ase`, `torch`, and `pyyaml`; supports any ASE calculator, cache evaluation, and exporters):

```bash
git clone https://github.com/lichman0405/mof-mlip-distill.git
cd mof-mlip-distill
pip install -e .
```

To enable the accelerated GPU-cached `FastMaceD3Target`:

```bash
pip install -e ".[mace]"
```

To run the test suite:

```bash
pip install -e ".[dev]"
pytest -v
```

> **PyTorch 2.6+ note**: Starting with PyTorch 2.6, `torch.load` defaults to `weights_only=True`, which can reject legacy pickled checkpoints in older `mace-torch` releases. Upgrading `mace-torch` is recommended. For trusted checkpoints, you may alternatively set `target.weights_only_compat: true` in YAML (or pass `weights_only_compat=True` to `FastMaceD3Target`).

## Quick Start

### 1. YAML and CLI

Generate a template or copy [configs/example_mace.yaml](configs/example_mace.yaml) / [configs/example_ase.yaml](configs/example_ase.yaml):

```bash
mof-distill init-config my_job.yaml --backend mace
mof-distill run my_job.yaml
```

Inspect fit metrics, grid memory footprint, and diagnostic warnings in a saved cache:

```bash
mof-distill inspect distill_cache/distill_<16-hex-sha>.npz
```

Export the 2B residual LUT to CSV or a 1B grid channel to a Gaussian `.cube` file (directly viewable in VESTA):

```bash
mof-distill export-2b distill_cache/distill_<16-hex-sha>.npz lut_2b.csv
mof-distill export-cube distill_cache/distill_<16-hex-sha>.npz grid_ch0.cube --channel 0 --unit kJ/mol
```

Derive a bit-identical 1B-only cache from an existing 1B+2B cache without re-running the MLIP:

```bash
mof-distill derive-1b distill_cache/distill_<16-hex-sha>.npz
```

Estimate zero-loading Henry coefficient ($K_H$) and adsorption heat ($Q_{st}^0$), extract distinct low-energy binding poses for DFT, or compare two distilled MLIPs:

```bash
mof-distill widom distill_cache/distill_<16-hex-sha>.npz -T 298.15 -n 50000
mof-distill sample-sites distill_cache/distill_<16-hex-sha>.npz -k 10 --min-sep 1.5 -o candidates.extxyz
mof-distill compare distill_cache/distill_<modelA>.npz distill_cache/distill_<modelB>.npz
```

### 2. Python API with Any ASE Calculator

Wrap any `ase.calculators.calculator.Calculator` implementing `get_potential_energy()` (e.g., SevenNet, Orb, MatterSim, MACE variants, or classical potentials) via `ASECalculatorTarget`:

```python
from ase.calculators.lj import LennardJones
from mof_distill import ASECalculatorTarget, DistilledPotential, distill, load_guest

guest = load_guest("co2")
calc = LennardJones(epsilon=0.01, sigma=3.2, rc=8.0)

target = ASECalculatorTarget(
    calculator=calc,
    cif_path="path/to/framework.cif",
    supercell=(1, 1, 2),
    guest=guest,
)

result = distill(
    cif_path="path/to/framework.cif",
    guest=guest,
    target=target,
    supercell=(1, 1, 2),
    n_1b=1200,
    n_2b=192,
    cv_folds=5,
    cache_dir="distill_cache",
)

pot = DistilledPotential.from_cache(result["cache_npz_path"])
energy_kJ, overlap = pot.eval_state(
    {
        "N": 1,
        "cx": [5.0], "cy": [5.0], "cz": [3.0],
        "qw": [1.0], "qx": [0.0], "qy": [0.0], "qz": [0.0],
    },
    unit="kJ/mol",
)
```

For MACE-MP / fine-tuned MACE models with optional DFT-D3(BJ), `FastMaceD3Target` caches the static periodic framework graph on GPU and accumulates atomic `node_energy` in `float64` even during `float32` forward passes:

```python
from mof_distill import FastMaceD3Target, distill, load_guest

guest = load_guest("co2")
target = FastMaceD3Target(
    cif_path="path/to/Mg-MOF-74.cif",
    supercell=(1, 1, 2),
    model="medium",
    dispersion=True,
    dispersion_xc="pbe",
    dtype="float32",
    device="cuda",
    guest=guest,
)
result = distill(cif_path="path/to/Mg-MOF-74.cif", guest=guest, target=target, supercell=(1, 1, 2))
```

For custom batched evaluators, no subclassing is needed—pass any object satisfying the `BatchTarget` protocol with `eval_batch(states) -> list[tuple[float, bool]]`, returning `(interaction_energy_K, overlap)` relative to the empty framework plus $N$ isolated guests.

## Built-in and Custom Guests

Built-in presets: `co2` (TraPPE), `co2_epm2`, `ch4` (all-atom rigid), `n2` (3-site with virtual COM charge), `h2` (3-site with virtual COM site), `ar`, `h2o` (rigid 3-site SPC/E), and `nh3` (rigid 4-site TraPPE).

Custom rigid guests can be supplied as YAML or JSON (virtual charge sites use `Z: 0` and are excluded from hard-core checks):

```yaml
name: my_linear_guest
formula: CO
is_isotropic: false
sites:
  - {symbol: C, Z: 6, pos: [-0.644, 0.0, 0.0], q: -0.02, eps_K: 47.0, sigma_A: 3.55}
  - {symbol: O, Z: 8, pos: [0.484, 0.0, 0.0], q: 0.02, eps_K: 60.0, sigma_A: 2.95}
```

Reference it in the main YAML via `guest: {file: my_linear_guest.yaml}` or embed it directly under `guest.inline`.

## Output Format and Caching

Each distillation run atomically writes a portable file pair into `output.cache_dir`:

- `distill_<sha16>.npz` — keeps the same array names and dtypes as `cuda-mof-gcmc` `v1.4`:
  - `grids_u_lj`: C-contiguous `float32`, shape `(n_chan, nz, ny, nx)`, in Kelvin.
  - `gg_com_lut_K`: C-contiguous `float32`, length `lut_bins` (default `128`), in Kelvin.
- `distill_<sha16>.json` — keeps every `cuda-mof-gcmc` `v1.4` metadata field while embedding the unit-cell and supercell lattice matrices (`unit_cell_H_A`, `supercell_H_A`), framework atomic numbers and fractional coordinates, `guest_spec`, `channel_map`, hard-core radii, unit conversion constants, array SHA-256 digests, optional `cv_2b` cross-validation metrics, `diagnostics.warnings`, and the full YAML config snapshot. Copying the `.npz` + `.json` pair to another machine is sufficient to call `DistilledPotential.from_cache()` offline without the original CIF.
- Legacy `cuda-mof-gcmc` caches without embedded coordinates can also be loaded via `DistilledPotential.from_cache("old.npz", cif_path="...", guest="co2")`.

The cache key `distill_sha256` hashes the structure content, supercell, guest geometry and parameters, grid dimensions, model file or `state_dict` digest, and **all numerical hyperparameters** (`s_lj_bounds`, `s_q2_bounds`, `lut_clip_K`, `r_cut_A`, `r_on_A`, `sigma_rbf_A`, `n_1b`, `n_2b`, `hard_core`, etc.), so changing any fitting knob triggers recomputation cleanly.

## Automatic Checks and Warnings

Defaults match `cuda-mof-gcmc` `v1.4` (`n_1b=1200`, `n_2b=192`, `spacing_A=0.11`, `max_grid_dim=256`, `s_lj_bounds=[0.65, 1.50]`, `s_q2_bounds=[0.50, 1.50]`, `lut_clip_K=400.0`, `fw_h_A=1.20`, `fw_heavy_A=1.48`, `gg_A=0.50`). During distillation, warnings are emitted via Python's `warnings` module and stored in `diagnostics.warnings`:

- **CIF partial-charge tolerance**: partial charges are ignored by default, and malformed tokens in `_atom_site_charge` columns are sanitized automatically since the electroneutral Ewald fit does not rely on CIF charges.
- **Supercell size guard**: `framework.supercell: auto` expands the cell so `0.48 * min_perp_width >= auto_min_r_cut_gg_A` (default `6.5 Å`). If a manual supercell yields `r_cut_gg < 4.5 Å`, a warning reports the recommended minimum supercell (set `strict_supercell: true` to raise an error instead; values `<= min_com_dist_A + 0.15` always raise).
- **Grid spacing & RAM alert**: if capping at `max_grid_dim` leaves an actual voxel spacing above `0.13 Å`, a warning prints the spacing and estimated `float32` grid RAM in MB.
- **2B bound & clipping alerts**: warns whenever `gg_lj_scale` or `gg_q_scale^2` hits its regression bound or more than `5%` of LUT bins are clipped at `±lut_clip_K`.

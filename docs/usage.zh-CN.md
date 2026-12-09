# 使用文档（CLI、YAML、Python API 与场景示例）

[English](usage.md) | **简体中文** | [← 返回 README](../README.zh-CN.md)

本文档汇总 `mof-distill` 目前提供的全部命令行接口、YAML 配置字段、Python API，以及基于蒸馏缓存完成典型分析任务的可运行脚本。

---

## 1. CLI 命令一览

安装包后会注册 `mof-distill` 命令行入口（也可以用 `python -m mof_distill.cli` 调用）。

| 子命令 | 作用 | 主要参数 |
| --- | --- | --- |
| `init-config <out.yaml>` | 生成带默认（`v1.4`）参数的完整 YAML 模板 | `--backend {mace,ase}`（默认 `mace`） |
| `run <config.yaml>` | 执行 1B 网格（及可选 2B 查表）蒸馏，若命中相同 SHA-256 缓存则直接复用 | `--force`（忽略已有缓存强制重算） |
| `inspect <cache.npz>` | 打印缓存哈希、超胞与网格尺寸、内存估算、1B/2B 拟合指标、可选交叉验证结果与警告 | — |
| `export-2b <cache.npz> <out.csv>` | 导出 2B 质心距离残差查表（列：`r_com_A, delta_u_K, delta_u_kJ_mol`） | — |
| `export-cube <cache.npz> <out.cube>` | 导出单个 1B 通道为 Gaussian `.cube` 文件（坐标与步长向量为 Bohr，可用 VESTA 打开） | `--channel 0`、`--unit {K,kJ/mol,eV}`（默认 `kJ/mol`）、`--cif <path>`（仅读取旧版 `cuda-mof-gcmc` 缓存时需要） |
| `derive-1b <cache.npz>` | 从已有 1B+2B 缓存零成本派生 1B-only 缓存（原样复制 `grids_u_lj`，置 `gg_lj_scale=1.0`、`gg_q_scale=1.0`、`gg_com_lut_K=0`） | `--cache-dir <dir>`（默认与源文件同目录） |

> **哪些场景目前没有单独的 CLI 子命令？** `mof-distill` 本身只负责蒸馏、检查和导出，不包含完整的 GCMC / Nested MC 采样引擎（需对接 [cuda-mof-gcmc](https://github.com/lichman0405/cuda-mof-gcmc) 等外部程序）。Widom 插入计算、低能 DFT 初始构型挑选、以及两个 MLIP 势能面对比目前通过 Python API 完成，可直接参考 [第 4 节](#4-常见场景脚本示例)。

### 常用命令示例

```bash
# 1. 生成配置模板
mof-distill init-config mgmof74_co2.yaml --backend mace

# 2. 执行蒸馏（重复执行同一份 YAML 会直接命中磁盘缓存）
mof-distill run mgmof74_co2.yaml

# 3. 忽略缓存强制重算
mof-distill run mgmof74_co2.yaml --force

# 4. 查看拟合精度、内存占用、交叉验证指标和警告
mof-distill inspect distill_cache/distill_0123456789abcdef.npz

# 5. 导出 2B 残差表和 1B 第 0 通道（如 CO2 中的 C）供 VESTA 可视化
mof-distill export-2b distill_cache/distill_0123456789abcdef.npz lut_2b.csv
mof-distill export-cube distill_cache/distill_0123456789abcdef.npz co2_C.cube --channel 0 --unit kJ/mol

# 6. 零开销派生逐比特一致的 1B-only 消融缓存
mof-distill derive-1b distill_cache/distill_0123456789abcdef.npz
```

---

## 2. YAML 配置说明

加载时会做严格的未知键校验，拼错字段名会直接报错，避免悄悄回退到默认值。完整模板见 [configs/example_mace.yaml](../configs/example_mace.yaml) 和 [configs/example_ase.yaml](../configs/example_ase.yaml)。

### `framework`
- `cif_path`：任何 ASE 可读的周期性结构文件路径（相对路径会优先按 YAML 文件所在目录解析）。
- `supercell`：`"auto"`（默认）或显式整数列表 `[na, nb, nc]`。设为 `"auto"` 时会自动取满足 `min_image_fraction * w_super >= auto_min_r_cut_gg_A` 的最小扩胞倍数。
- `auto_min_r_cut_gg_A`：`supercell: auto` 时的目标最小二体截断半径（默认 `6.5 Å`）。
- `use_cif_charges_for_sampling`：默认 `false`。仅在采样锚点时决定是否把极性原子优先纳入近邻锚点；电中性 Ewald 拟合本身不依赖 CIF 偏电荷。

### `guest`
- `preset`：可选 `co2`、`co2_epm2`、`ch4`、`n2`、`h2`、`ar`、`h2o`、`nh3`。
- `file`：可选，自定义客体的 YAML/JSON 文件路径（优先级高于 `preset`）。
- `inline`：可选，直接内嵌客体字典，需包含 `name`、`formula`、`is_isotropic`、`sites`（优先级最高）。

### `hard_core`
- `fw_h_A`（`1.20`）、`fw_heavy_A`（`1.48`）、`gg_A`（`0.50`）：连续坐标多像精确 MIC 硬核截断半径（单位 `Å`），默认排除 `Z <= 0` 的虚拟位点（`virtual_sites_excluded: true`）。

### `one_body`
- `n_samples`（`1200`）：交给 MLIP 计算的分层单分子采样数。
- `r_cut_A`（`8.0`）、`r_on_A`（`6.5`）：短程径向截断半径与余弦平滑起始距离。
- `sigma_rbf_A`（`0.34`）、`mu_centers_A`：高斯径向基宽度及默认 13 个中心（`1.75` 到 `6.15 Å`）。
- `ewald_alpha`（`0.30`）、`k_max`（`2.0`）：周期性 Ewald 屏蔽系数与倒空间截断。
- `d_clash_h_A`（`1.65`）、`d_clash_heavy_A`（`1.78`）、`max_energy_K`（`15000.0`）：候选池碰撞过滤阈值与高能剔除上限。
- `val_fraction`（`0.15`）：留出验证比例，用于汇报 `r2_1b`、`mae_1b_kJ_mol`、`rmse_1b_kJ_mol` 和 `mae_pocket_kJ_mol`（最终渲染网格会用全部保留样本重新拟合）。
- `grid_clip_K`（`[-20000.0, 80000.0]`）：格点能量裁剪范围，确保壁面附近插值保持有限值。

### `two_body`
- `enabled`（`true`）：设为 `false` 则跳过二体采样（即 1B-only）。
- `n_samples`（`192`）：孔道内二聚体采样数（单体能量直接复用第 1 阶段结果）。
- `s_lj_bounds`（`[0.65, 1.50]`）、`s_q2_bounds`（`[0.50, 1.50]`）：`gg_lj_scale` 与 `gg_q_scale^2` 的回归上下界。
- `lut_clip_K`（`400.0`）、`lut_bins`（`128`）、`lut_r_min_A`（`2.0`）、`lut_inner_zero_A`（`2.75`）：一维质心残差查表的区间、点数和截断上限。
- `cv_folds`（`0`）：设为 `>= 2`（如 `5`）时，对实际部署的 `float32` LUT 做 $K$ 折交叉验证，结果写入 JSON 中的 `cv_2b`。
- `min_recommended_r_cut_A`（`4.5`）、`strict_supercell`（`false`）：手动超胞过小导致 `r_cut_gg` 低于阈值时发出警告（设为 `true` 时直接报错）。

### `grid`
- `spacing_A`（`0.11`）：沿单胞三个晶矢的目标网格步长（向上取整到 `multiple_of: 8` 的倍数）。
- `dims`（`null`）：可选显式 `[nx, ny, nz]` 覆盖值。
- `min_grid_dim`（`32`）、`max_grid_dim`（`256`）、`warn_spacing_A`（`0.13`）：格点数上下限及粗网格内存警告阈值。

### `target`
- `backend`：`"mace"`（`FastMaceD3Target`）或 `"ase"`（`ASECalculatorTarget`）。
- `"mace"` 常用项：`model`、`device`（`"auto"` / `"cuda"` / `"cpu"`）、`dtype`（`"float32"` / `"float64"`）、`dispersion`（`true`）、`dispersion_xc`（`"pbe"`）、`mace_chunk`（`null`）、`weights_only_compat`（`false`）。
- `"ase"` 常用项：`ase_factory`（格式 `"module.path:ClassName"`）、`ase_kwargs`（传给工厂函数的参数字典）、`isolated_box_A`（`30.0`），以及可选的 `model` 标识与 `model_sha256`。

### `output`
- `cache_dir`（`"distill_cache"`）、`force_recompute`（`false`）、`verbose`（`true`）。
- `export_2b_csv`（`""`）、`export_cube_dir`（`""`）、`export_cube_unit`（`"kJ/mol"`）：运行结束或命中缓存后自动顺带导出的路径。

---

## 3. 核心 Python API

### 刚体构型字典格式

传入 `BatchTarget.eval_batch()` 和 `DistilledPotential` 的构型字典使用长度为 `N` 的数组，坐标单位为 `Å`，单位四元数顺序为 `(w, x, y, z)`：

```python
state = {
    "N": 2,
    "cx": [2.1, 6.4], "cy": [3.5, 4.0], "cz": [1.8, 5.2],
    "qw": [1.0, 1.0], "qx": [0.0, 0.0], "qy": [0.0, 0.0], "qz": [0.0, 0.0],
}
```

### `DistilledPotential` 常用方法

- `DistilledPotential.from_cache(npz_path, cif_path=None, guest=None)`：加载 `.npz` + `.json`。只有读取旧版不含原子坐标的 `cuda-mof-gcmc` 缓存时才需要手动传 `cif_path` 和 `guest`。
- `eval_1b(state, check_overlap=True, unit="K") -> (energy, overlap)`
- `eval_1b_points(coords, channel=0, fractional=False, unit="K") -> ndarray`：对单个 1B 通道做向量化批量插值查询。
- `eval_2b(state, check_overlap=True, unit="K") -> (energy, overlap)`
- `eval_state(state, check_overlap=True, unit="K") -> (energy, overlap)`
- `eval_ase(atoms, n_framework_atoms=None, check_overlap=True, rigidity_tol_A=0.05, unit="K") -> (energy, overlap)`：直接评估“超胞框架原子 + `N` 个客体原子”拼接而成的 `ase.Atoms`，会自动跨周期边界展开客体并拦截畸变超过 `rigidity_tol_A` 的构型。

能量单位支持 `"K"`、`"kJ/mol"`、`"eV"`。

---

## 4. 常见场景脚本示例

### 示例：Widom 插入计算 KH 与 Qst0

基于已蒸馏的 1B 网格估算质量亨利系数 $K_H$（`mol / (kg·Pa)`）与零负载等量吸附热 $Q_{st}^0$（`kJ/mol`）：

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

### 示例：筛选低能吸附位点作为 DFT 初猜

在单胞内随机投点，按 1B 能量从低到高去重（质心间距不小于 `min_sep_A`），导出成 `extxyz` 供后续 DFT 优化：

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
print(f"已保存 {len(selected_frames)} 个候选构型；最低 U_1B = {selected_frames[0].info['u_1b_kJ_mol']:.2f} kJ/mol")
```

### 示例：横向对比两个 MLIP 的 1B 势能面

对同一框架、客体和相同 `grid.dims` 分别蒸馏后，可直接统计可及孔道区域（例如任一模型能量 `<= 10 kJ/mol` 的格点）的差异：

```python
import numpy as np
from mof_distill import load_distill_cache

K_TO_KJMOL = 8.31446261815324e-3
a = load_distill_cache("distill_cache/distill_<modelA>.npz")
b = load_distill_cache("distill_cache/distill_<modelB>.npz")

ga = a["grids_u_lj"].astype(np.float64) * K_TO_KJMOL
gb = b["grids_u_lj"].astype(np.float64) * K_TO_KJMOL
assert ga.shape == gb.shape, f"网格尺寸不一致: {ga.shape} vs {gb.shape}"

for ch in range(ga.shape[0]):
    mask = (ga[ch] <= 10.0) | (gb[ch] <= 10.0)
    diff = ga[ch][mask] - gb[ch][mask]
    print(f"ch {ch}: mean={diff.mean():+.2f}, MAE={np.abs(diff).mean():.2f}, RMSE={np.sqrt((diff**2).mean()):.2f} kJ/mol")
```

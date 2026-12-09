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
| `widom <cache.npz>` | 通过 Widom 插入估算亨利系数 $K_H$（无量纲、`mol/(kg·Pa)`、`mmol/(g·bar)`）与零负载吸附热 $Q_{st}^0$（`kJ/mol`），带分块标准误 | `-T/--temperature 298.15`、`-n/--trials 50000`、`--blocks 5`、`--seed 0`、`--batch-size 8192`、`--out-json <path>`、`--cif <path>`、`--guest <name>` |
| `sample-sites <cache.npz>` | 在单胞内随机采样刚体构型，按周期最小像间距去重并导出前 `top_k` 个最低能位点（`.cif`/`.vasp` 等单帧格式自动编号输出） | `-k/--top-k 10`、`-n/--trials 20000`、`--min-sep 1.5`、`--seed 0`、`-o/--output <path>`、`--cif <path>`、`--guest <name>` |
| `compare <cache_a.npz> <cache_b.npz>` | 对比两个蒸馏缓存的可及孔道 1B 网格（`min(U_A, U_B) <= cutoff`）及 2B 缩放因子 / 残差 LUT（差值为 `A - B`，单位 `kJ/mol`） | `--energy-cutoff 10.0`、`--out-json <path>` |

> **范围说明**：有限负载下的完整 GCMC / Nested MC 等温线采样不包含在本库内，请将生成的 `.npz` + `.json` 交给 [cuda-mof-gcmc](https://github.com/lichman0405/cuda-mof-gcmc) 等外部采样引擎。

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

# 7. 在 298.15 K 下用 Widom 插入估算 K_H 与 Q_st^0，并将分块统计写入 JSON
mof-distill widom distill_cache/distill_0123456789abcdef.npz -T 298.15 -n 50000 --blocks 5 --out-json widom_298K.json

# 8. 筛选质心间距 >= 1.5 A 的前 10 个最低能位点，导出给 DFT 优化
mof-distill sample-sites distill_cache/distill_0123456789abcdef.npz -k 10 -n 20000 --min-sep 1.5 -o dft_candidates.extxyz
# 使用 .cif 等单帧格式时会自动拆分为 site_01.cif, site_02.cif, ...
mof-distill sample-sites distill_cache/distill_0123456789abcdef.npz -k 5 --min-sep 1.5 -o sites/site.cif

# 9. 对比同一框架、客体与网格尺寸下两个 MLIP 的蒸馏缓存
mof-distill compare distill_cache/distill_<modelA>.npz distill_cache/distill_<modelB>.npz --energy-cutoff 10.0 --out-json diff.json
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

### 分析函数

新增的三个 CLI 子命令都直接对应顶层导出的 Python 函数：

- `widom_insertion(pot_or_path, temperature_K=298.15, n_trials=50_000, n_blocks=5, seed=0, batch_size=8192, cif_path=None, guest=None) -> dict`
- `sample_adsorption_sites(pot_or_path, top_k=10, n_trials=20_000, min_sep_A=1.5, seed=0, batch_size=8192, out_path=None, cif_path=None, guest=None) -> dict`
- `compare_caches(cache_a, cache_b, energy_cutoff_kJ_mol=10.0) -> dict`

---

## 4. Python 调用示例

```python
from mof_distill import compare_caches, sample_adsorption_sites, widom_insertion

# 复用同一份 1B 网格扫多个温度下的 K_H 和 Q_st^0
for T in (273.15, 298.15, 323.15):
    w = widom_insertion("distill_cache/distill_<sha16>.npz", temperature_K=T, n_trials=50_000, n_blocks=5)
    print(f"T={T:.2f} K | K_H={w['kh_mmol_g_bar']:.3e} +/- {w['kh_mmol_g_bar_sem']:.1e} mmol/(g*bar) | Q_st^0={w['qst0_kJ_mol']:.2f} kJ/mol")

# 导出前 10 个质心间距 >= 1.5 A 的最低能构型（每个元素 c['atoms'] 为 ASE Atoms）
sites = sample_adsorption_sites(
    "distill_cache/distill_<sha16>.npz",
    top_k=10,
    n_trials=20_000,
    min_sep_A=1.5,
    out_path="dft_candidates.extxyz",
)
print(sites["written_files"], sites["candidates"][0]["u_1b_kJ_mol"])

# 对比相同 grid.dims 下两个模型的蒸馏缓存（差值为 A - B，单位 kJ/mol）
diff = compare_caches("distill_cache/distill_<modelA>.npz", "distill_cache/distill_<modelB>.npz", energy_cutoff_kJ_mol=10.0)
for ch in diff["channels"]:
    print(ch["channel"], ch["symbol"], ch["mae_kJ_mol"], ch["pearson_r"])
```

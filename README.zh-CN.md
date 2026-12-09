# mof-mlip-distill

[English](README.md) | **简体中文**

[![Python >=3.9](https://img.shields.io/badge/Python-%3E%3D3.9-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![NumPy >=1.22](https://img.shields.io/badge/NumPy-%3E%3D1.22-013243?logo=numpy&logoColor=white)](https://numpy.org/)
[![SciPy >=1.9](https://img.shields.io/badge/SciPy-%3E%3D1.9-8CAAE6?logo=scipy&logoColor=white)](https://scipy.org/)
[![ASE >=3.22](https://img.shields.io/badge/ASE-%3E%3D3.22-4B8BBE)](https://wiki.fysik.dtu.dk/ase/)
[![PyTorch >=2.0](https://img.shields.io/badge/PyTorch-%3E%3D2.0-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![PyYAML >=6.0](https://img.shields.io/badge/PyYAML-%3E%3D6.0-CB171E?logo=yaml&logoColor=white)](https://pyyaml.org/)
[![mace-torch >=0.3.6 (optional)](https://img.shields.io/badge/mace--torch-%3E%3D0.3.6_(optional)-2E7D32)](https://github.com/ACEsuit/mace)
[![torch-dftd >=0.4.0 (optional)](https://img.shields.io/badge/torch--dftd-%3E%3D0.4.0_(optional)-2E7D32)](https://github.com/pfnet-research/torch-dftd)

独立的 1B + 2B 机器学习势（MLIP）参考势自蒸馏工具库，从 [cuda-mof-gcmc](https://github.com/lichman0405/cuda-mof-gcmc) 中拆出，用来为“刚性多孔框架 + 刚性客体分子”自动生成：

1. **1B 三维一体能量网格**：按周期性配位环境自动给框架原子分类，采样单分子构型后做带约束的短程径向基 + 电中性 Ewald 回归，再把每个对称独立实原子通道渲染到单胞周期网格 `grids_u_lj`（形状 `(n_chan, nz, ny, nx)`，`float32`，单位 `K`）。
2. **2B 分子间二体残差修正表（可选）**：复用已算过的低能单分子构型在超胞内拼出客体二聚体，拟合经典 shifted-LJ 缩放因子 `gg_lj_scale`、DSF 静电缩放因子 `gg_q_scale`（内部约束 `gg_q_scale^2`），以及 128 点质心距离残差查表 `gg_com_lut_K`（`float32`，单位 `K`）。

核心包不依赖 C++/Fortran 编译器，任意正交、六方（如 120°）和三斜晶胞的周期性硬核距离检查均采用纯 NumPy 多像精确最小像算法，与 `cuda-mof-gcmc/include/hard_core.hpp` 数学一致。

核心包不依赖 C++/Fortran 编译器，任意正交、六方（如 120°）和三斜晶胞的周期性硬核距离检查均采用纯 NumPy 多像精确最小像算法，与 `cuda-mof-gcmc/include/hard_core.hpp` 数学一致。

完整的 CLI 参数说明、YAML 配置字段、缓存格式以及各场景脚本示例请见文档：**[中文使用文档](docs/usage.zh-CN.md)** | **[English Usage Guide](docs/usage.md)**。

## 应用场景与现有接口

它解决的是“直接用 MLIP 做吸附采样太慢，用 UFF/DREIDING 经典力场又不够准”之间的中间层问题，尤其适合带开放金属位点、极性官能团、少见金属或缺少现成力场/偏电荷参数的新材料：

| 应用场景 | 说明 | 当前支持方式 |
| --- | --- | --- |
| **给 MLIP 级 GCMC / 嵌套 MC 做提议势** | 先用轻量 1B 网格 + 2B 查表批量生成贴近真实分布的候选构型，再交给原 MLIP 重加权或做接受/拒绝，严格保留原 MLIP 热力学分布 | CLI `run` / `derive-1b` 生成 `.npz` + `.json`，配合外部引擎（如 `cuda-mof-gcmc`）使用 |
| **零负载性质（Widom 插入）与高通量初筛** | 计算亨利系数（$K_H$）、零负载吸附热（$Q_{st}^0$）并排序材料；无需提前算 DDEC/QEq 偏电荷（电中性 Ewald 会自动拟有效电荷） | CLI `widom`（带分块标准误及可选 JSON 导出）与 Python `widom_insertion()` |
| **优先吸附位点可视化与 DFT 初猜筛选** | 把 1B 网格导出为 `.cube` 拖进 VESTA 看孔道能量分布；或在 DFT 优化前先批量挑出去重后的低能初始吸附构型 | CLI `export-cube`（VESTA）+ `sample-sites`（`.extxyz` / 自动编号 `.cif`）与 Python `sample_adsorption_sites()` |
| **多温度、多压力扫描直接复用** | 蒸馏结果只取决于框架、气体和模型权重，与温压无关；算一次按 SHA-256 缓存，后续多个 $(T, P)$ 点直接复用 | CLI `run`（自动命中缓存） |
| **横向对比不同机器学习势** | 通过通用 ASE 接口切换 MACE、SevenNet、Orb、MatterSim 或微调权重，快速对比可及孔道 1B 势能面与 2B 残差差异 | CLI `compare`（配合 `inspect` / `export-2b`）与 Python `compare_caches()` |
| **近似代理势快速估等温线** | 探索阶段可直接将导出的 `.npz` 网格和 2B 查表喂给刚体 GCMC 估量级与曲线形状（需要精确发表级数值时建议套回 Nested MC 或抽样校核） | 需外部刚体 GCMC 引擎读取 `.npz` + `.json` |

## 适用边界（请先看）

这是一个**只给能量的刚性分子代理势**，适合用于刚体蒙特卡洛（GCMC / Nested MC）、Widom 插入、孔道吸附位点打分和快速初筛。

- **不能用于分子动力学（MD）或基于梯度的几何优化。** 一体网格默认使用 4 点 Lagrange 周期三次插值，能量精度为 $O(h^4)$，但在体素边界处一阶导数不连续（且当邻域格点绝对值达到 `5.0e4 K` 时会回退到三线性插值以抑制 Gibbs 振荡），不提供光滑解析力。
- **不适合强柔性框架或长链柔性客体。** 有明显呼吸效应/开孔行为的 MOF，或构象变化很大的长链分子不符合刚体假设；调用 `DistilledPotential.eval_ase()` 时如果客体几何相对模板的 RMSD 超过 `0.05 Å` 会直接报错。
- **不适合化学吸附。** 涉及断键、成键或质子转移的体系（如化学吸收、解离吸附）不在适用范围内。
- 2B 修正是质心距离的一维各向同性残差表，主要用于吸收孔道内平均尺度上的有效屏蔽与色散残差，不替代精确方向性多体相互作用。

## 安装

基础安装（仅依赖 `numpy`、`scipy`、`ase`、`torch`、`pyyaml`，可用于通用 ASE 计算器、读取缓存和导出）：

```bash
git clone https://github.com/lichman0405/mof-mlip-distill.git
cd mof-mlip-distill
pip install -e .
```

如果需要使用内置的 GPU 静态框架图加速版 `FastMaceD3Target`：

```bash
pip install -e ".[mace]"
```

运行单元测试：

```bash
pip install -e ".[dev]"
pytest -v
```

> **PyTorch 2.6+ 提示**：PyTorch 2.6 起 `torch.load` 默认改为 `weights_only=True`，较旧版本的 `mace-torch` 加载权重时可能报错。建议先升级 `mace-torch`；如果确认所用 checkpoint 文件可信，可在 YAML 中设置 `target.weights_only_compat: true`（或在构造 `FastMaceD3Target` 时传 `weights_only_compat=True`）。

## 快速开始

### 1. 用 YAML 和命令行运行

先生成一份模板，或直接复制 [configs/example_mace.yaml](configs/example_mace.yaml) / [configs/example_ase.yaml](configs/example_ase.yaml)：

```bash
mof-distill init-config my_job.yaml --backend mace
mof-distill run my_job.yaml
```

查看已有缓存的拟合指标、网格内存占用和警告：

```bash
mof-distill inspect distill_cache/distill_<16位哈希>.npz
```

导出 2B 残差表（CSV）和 1B 能量网格（Gaussian `.cube`，可直接用 VESTA 打开）：

```bash
mof-distill export-2b distill_cache/distill_<16位哈希>.npz lut_2b.csv
mof-distill export-cube distill_cache/distill_<16位哈希>.npz grid_ch0.cube --channel 0 --unit kJ/mol
```

从已算好的 1B+2B 缓存零成本派生出 1B 网格逐比特一致的 1B-only 缓存：

```bash
mof-distill derive-1b distill_cache/distill_<16位哈希>.npz
```

直接计算零负载亨利系数（$K_H$）与吸附热（$Q_{st}^0$）、导出低能 DFT 初猜构型，或对比两个 MLIP 的蒸馏结果：

```bash
mof-distill widom distill_cache/distill_<16位哈希>.npz -T 298.15 -n 50000
mof-distill sample-sites distill_cache/distill_<16位哈希>.npz -k 10 --min-sep 1.5 -o candidates.extxyz
mof-distill compare distill_cache/distill_<modelA>.npz distill_cache/distill_<modelB>.npz
```

### 2. 在 Python 里接入任意 ASE Calculator

只要实现了 `ase.calculators.calculator.Calculator` 的 `get_potential_energy()`（例如 SevenNet、Orb、MatterSim、其他 MACE 变体或经典势），都可以用 `ASECalculatorTarget` 包一层直接蒸馏：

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

也可以使用加速版 `FastMaceD3Target`（缓存刚性框架在 GPU 上的周期邻居图，前向可选 `float32`，原子 `node_energy` 累加固定在 `float64`）：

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

如果想直接对接自定义的批处理推理接口，不需要继承基类，只需提供满足 `BatchTarget` 协议的对象：实现 `eval_batch(states) -> list[tuple[float, bool]]`，返回相对空框架与 $N$ 个孤立客体分子的相互作用能（单位 `K`）和重叠标记即可。

## 内置客体与自定义客体

内置预设：`co2`（TraPPE）、`co2_epm2`、`ch4`（全原子刚性）、`n2`（三点含质心虚电荷）、`h2`（三点含质心虚位点）、`ar`、`h2o`（SPC/E 刚性三点）、`nh3`（TraPPE 刚性四点）。

自定义客体可通过 YAML 或 JSON 文件提供（虚拟电荷位点设 `Z: 0`，会被自动排除出硬核判断）：

```yaml
name: my_linear_guest
formula: CO
is_isotropic: false
sites:
  - {symbol: C, Z: 6, pos: [-0.644, 0.0, 0.0], q: -0.02, eps_K: 47.0, sigma_A: 3.55}
  - {symbol: O, Z: 8, pos: [0.484, 0.0, 0.0], q: 0.02, eps_K: 60.0, sigma_A: 2.95}
```

在主配置里写 `guest: {file: my_linear_guest.yaml}`，或直接写在 `guest.inline` 下。

## 输出格式与缓存机制

每次运行都会在 `output.cache_dir` 下原子写入一对文件：

- `distill_<sha16>.npz`：保留与 `cuda-mof-gcmc` `v1.4` 相同的键名与数据类型：
  - `grids_u_lj`：`float32`，C 连续，轴序 `(n_chan, nz, ny, nx)`，单位 `K`。
  - `gg_com_lut_K`：`float32`，长度 `lut_bins`（默认 `128`），单位 `K`。
- `distill_<sha16>.json`：保留 `cuda-mof-gcmc` `v1.4` 所需字段，同时内嵌单胞矩阵 `unit_cell_H_A`、超胞矩阵 `supercell_H_A`、框架原子分数坐标、客体模板 `guest_spec`、通道映射 `channel_map`、硬核参数、单位换算常数、数组 SHA-256 校验值、2B 交叉验证结果 `cv_2b`、诊断警告 `diagnostics.warnings` 和完整配置快照。把这对 `.npz` + `.json` 复制到另一台机器即可直接用 `DistilledPotential.from_cache()` 读取，不再依赖原 CIF 文件。
- 如果拿它打开旧版 `cuda-mof-gcmc` 产出的缓存（JSON 里没有内嵌原子坐标），调用 `DistilledPotential.from_cache("old.npz", cif_path="...", guest="co2")` 即可。

缓存指纹 `distill_sha256` 会纳入结构文件内容、超胞、客体几何与参数、网格维度、模型权重/文件哈希以及**所有可调数值超参数**（包括 `s_lj_bounds`、`s_q2_bounds`、`lut_clip_K`、`r_cut_A`、`r_on_A`、`sigma_rbf_A`、`n_1b`、`n_2b`、`hard_core` 等），改动任何一项都会自动触发重算，不会误命中旧缓存。

## 自动检查与默认提醒

默认参数沿用 `cuda-mof-gcmc` `v1.4`（`n_1b=1200`、`n_2b=192`、`spacing_A=0.11`、`max_grid_dim=256`、`s_lj_bounds=[0.65, 1.50]`、`s_q2_bounds=[0.50, 1.50]`、`lut_clip_K=400.0`、`fw_h_A=1.20`、`fw_heavy_A=1.48`、`gg_A=0.50`）。运行中会自动做以下检查并记录到 `diagnostics.warnings`：

- **CIF 偏电荷容错**：默认忽略 CIF 中的偏电荷列；遇到缺失或格式异常的 `_atom_site_charge` 字段时会自动清洗后读取，不影响电中性 Ewald 拟合。
- **超胞尺寸检查**：`framework.supercell: auto` 会按 `0.48 * min_perp_width >= auto_min_r_cut_gg_A`（默认 `6.5 Å`）自动扩胞；手动指定超胞导致 `r_cut_gg < 4.5 Å` 时会发出警告并给出建议的最小扩胞倍数（若 `strict_supercell: true` 或 `r_cut_gg <= min_com_dist_A + 0.15` 则直接报错）。
- **网格间距与内存提醒**：大晶胞触发 `max_grid_dim` 上限导致实际步长超过 `0.13 Å` 时，会自动警告并打印当前 `float32` 网格内存占用（MB）。
- **2B 贴边与截断提醒**：若 `gg_lj_scale` 或 `gg_q_scale^2` 顶到拟合边界，或超过 `5%` 的 2B LUT 区间被 `±lut_clip_K` 截断，会自动提醒并建议配合 `cv_folds: 5` 复核。

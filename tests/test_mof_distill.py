"""CPU-only verification suite for mof-mlip-distill."""

from __future__ import annotations

import csv
import math
from pathlib import Path
import time
import warnings
import numpy as np
import pytest
import yaml
from ase import Atoms
from ase.io import write as ase_write
from ase.io.cube import read_cube

from mof_distill import (
    ASECalculatorTarget,
    DistillConfig,
    DistilledPotential,
    GuestSite,
    GuestSpec,
    HardCoreRule,
    PRESET_GUESTS,
    check_mol_fw_hard_core,
    check_pair_gg_hard_core,
    check_state_hard_core,
    cli,
    compare_caches,
    config_from_dict,
    derive_only_1b_cache,
    distill,
    distill_from_config,
    export_1b_cube,
    export_2b_csv,
    load_config,
    load_guest,
    mic_min_r2_frac_exact,
    sample_adsorption_sites,
    tricubic_periodic,
    widom_insertion,
)
from mof_distill._utils import EV_TO_K, K_TO_KJMOL, load_framework_cif
from mof_distill.distill import make_distilled_guest_spec, unscaled_gg_pair_energy_K
from mof_distill.hard_core import state_site_positions


def _write_cage_cif(path: Path, box: float = 11.0) -> Path:
    """Create a simple open 2-element cubic porous cage CIF for fast offline testing."""
    positions = [
        (0.0, 0.0, 0.0),
        (0.5 * box, 0.0, 0.0),
        (0.0, 0.5 * box, 0.0),
        (0.0, 0.0, 0.5 * box),
    ]
    atoms = Atoms(["Mg", "O", "O", "O"], positions=positions, cell=[box, box, box], pbc=True)
    ase_write(str(path), atoms, format="cif")
    return path


class _Synthetic2BTarget:
    """Fast deterministic BatchTarget with smooth 1B exponential+LJ and known 2B COM residual."""

    def __init__(self, uc: Atoms, supercell: tuple[int, int, int], guest: GuestSpec, residual_amp_K: float = -180.0):
        self.fw = uc.repeat(supercell)
        self.H = np.asarray(self.fw.get_cell(), dtype=np.float64)
        self.inv_H = np.linalg.inv(self.H)
        self.fw_pos = np.asarray(self.fw.get_positions(), dtype=np.float64)
        self.fw_frac = np.mod(np.asarray(self.fw.get_scaled_positions(), dtype=np.float64), 1.0)
        self.guest = make_distilled_guest_spec(guest)
        self.residual_amp_K = float(residual_amp_K)
        self.model_name = "synthetic_2b"
        self.model_sha256 = f"synthetic:{residual_amp_K:.2f}"
        self.calls = 0

    def _e1(self, pos_real: np.ndarray) -> float:
        df = (pos_real @ self.inv_H)[:, None, :] - self.fw_frac[None, :, :]
        df -= np.floor(df + 0.5)
        dr = df @ self.H
        r = np.sqrt(np.sum(dr * dr, axis=-1))
        sig = 2.8
        sr6 = (sig / np.maximum(r, 1.5)) ** 6
        return float(np.sum(4.0 * 90.0 * (sr6 * sr6 - sr6) * (r < 7.0)))

    def eval_batch(self, states):
        self.calls += len(states)
        out = []
        r_cut = min(11.0, 0.48 * float(np.min(1.0 / np.linalg.norm(self.inv_H, axis=0))))
        for st in states:
            n = int(st["N"])
            if n == 0:
                out.append((0.0, False))
                continue
            sp = state_site_positions(st, self.guest, real_only=True)
            e = sum(self._e1(sp[i]) for i in range(n))
            if n == 2:
                ca = np.array([st["cx"][0], st["cy"][0], st["cz"][0]], dtype=np.float64)
                cb = np.array([st["cx"][1], st["cy"][1], st["cz"][1]], dtype=np.float64)
                qa = np.array([[st["qw"][0], st["qx"][0], st["qy"][0], st["qz"][0]]], dtype=np.float64)
                qb = np.array([[st["qw"][1], st["qx"][1], st["qy"][1], st["qz"][1]]], dtype=np.float64)
                ulj, uq, rcom, _ = unscaled_gg_pair_energy_K(ca, qa, cb, qb, self.H, self.inv_H, self.guest, r_cut)
                bump = self.residual_amp_K * math.exp(-0.5 * ((rcom - 3.9) / 0.55) ** 2)
                e += 0.90 * ulj + 0.85 * uq + bump
            out.append((float(e), False))
        return out


@pytest.mark.parametrize(
    "H",
    [
        # 120-degree hexagonal cell (MOF-74 style)
        np.array([[10.0, 0.0, 0.0], [-5.0, 10.0 * math.sqrt(3.0) / 2.0, 0.0], [0.0, 0.0, 6.8]]),
        # Strongly skewed triclinic cell where naive single-image rounding fails often
        np.array([[6.2, 0.0, 0.0], [4.9, 3.8, 0.0], [2.4, 2.7, 4.1]]),
    ],
)
def test_exact_mic_matches_brute_force(H: np.ndarray):
    rng = np.random.default_rng(42)
    df = rng.uniform(-1.5, 1.5, size=(200, 3))
    r_cut = 3.2
    got = mic_min_r2_frac_exact(df, H, r_cut=r_cut)

    grid = np.arange(-4, 5, dtype=np.float64)
    shifts = np.stack(np.meshgrid(grid, grid, grid, indexing="ij"), axis=-1).reshape(-1, 3)
    df_wrap = df - np.floor(df + 0.5)
    dr = (df_wrap[:, None, :] + shifts[None, :, :]) @ H
    ref = np.min(np.sum(dr * dr, axis=-1), axis=1)

    within = ref <= r_cut * r_cut
    assert np.any(within)
    assert np.allclose(got[within], ref[within], atol=1e-12, rtol=1e-12)
    assert np.all(got[~within] >= r_cut * r_cut - 1e-12)


def test_hard_core_boundaries_virtual_sites_and_speed():
    H = np.array([[10.0, 0.0, 0.0], [-5.0, 10.0 * math.sqrt(3.0) / 2.0, 0.0], [0.0, 0.0, 6.8]])
    inv_H = np.linalg.inv(H)
    fw_frac = np.array([[0.0, 0.0, 0.0]])
    rule = HardCoreRule(fw_h_A=1.20, fw_heavy_A=1.48, gg_A=0.50, virtual_sites_excluded=True)

    # Strict inequality around r_fw_h and r_fw_heavy across periodic boundary (shifted by lattice vector b)
    shift = H[1] - H[2]
    assert check_mol_fw_hard_core(np.array([shift + [1.20 - 1e-4, 0.0, 0.0]]), np.array([1]), fw_frac, H, inv_H, rule)
    assert not check_mol_fw_hard_core(np.array([shift + [1.20 + 1e-4, 0.0, 0.0]]), np.array([1]), fw_frac, H, inv_H, rule)
    assert check_mol_fw_hard_core(np.array([shift + [1.48 - 1e-4, 0.0, 0.0]]), np.array([8]), fw_frac, H, inv_H, rule)
    assert not check_mol_fw_hard_core(np.array([shift + [1.48 + 1e-4, 0.0, 0.0]]), np.array([8]), fw_frac, H, inv_H, rule)

    # Virtual site (Z == 0) coincident with framework atom or another virtual site does not trigger overlap
    n2 = load_guest("n2")
    assert not check_mol_fw_hard_core(np.array([[0.0, 0.0, 0.0]]), np.array([0]), fw_frac, H, inv_H, rule)
    assert not check_pair_gg_hard_core(
        np.array([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]]),
        np.array([[0.0, 0.0, 0.0], [6.0, 0.0, 0.0]]),
        np.array([0, 7]),
        H,
        inv_H,
        rule,
    )
    assert check_pair_gg_hard_core(
        np.array([[0.0, 0.0, 0.0]]),
        np.array([shift + [0.50 - 1e-4, 0.0, 0.0]]),
        np.array([6]),
        H,
        inv_H,
        rule,
    )
    assert not check_pair_gg_hard_core(
        np.array([[0.0, 0.0, 0.0]]),
        np.array([shift + [0.50 + 1e-4, 0.0, 0.0]]),
        np.array([6]),
        H,
        inv_H,
        rule,
    )

    state = {
        "N": 10,
        "cx": np.linspace(2.0, 7.0, 10),
        "cy": np.full(10, 4.0),
        "cz": np.full(10, 3.4),
        "qw": np.ones(10),
        "qx": np.zeros(10),
        "qy": np.zeros(10),
        "qz": np.zeros(10),
    }
    t0 = time.perf_counter()
    check_state_hard_core(state, n2, fw_frac, H, (1, 1, 2), rule)
    assert (time.perf_counter() - t0) < 0.05


def test_tricubic_periodic_order_periodicity_and_fallback():
    def fn(x, y, z):
        tau = 2.0 * math.pi
        return np.sin(tau * x) * np.cos(tau * y) + 0.5 * np.cos(tau * z)

    rng = np.random.default_rng(7)
    pts = rng.random((200, 3))
    truth = fn(pts[:, 0], pts[:, 1], pts[:, 2])

    errs = []
    for n in (16, 32):
        s = np.arange(n, dtype=np.float64) / n
        kz, ky, kx = np.meshgrid(s, s, s, indexing="ij")
        grid = fn(kx, ky, kz).astype(np.float32)
        pred = tricubic_periodic(grid, pts)
        errs.append(float(np.max(np.abs(pred - truth))))
        # Exact periodicity across integer lattice translations
        shifted = pts + rng.integers(-3, 4, size=pts.shape)
        assert np.allclose(pred, tricubic_periodic(grid, shifted), atol=1e-6)

    assert errs[0] / errs[1] > 12.0

    # Trilinear fallback when a stencil neighbor hits smooth_limit
    spike = np.zeros((8, 8, 8), dtype=np.float32)
    spike[0, 0, 0] = 6.0e4
    val = float(tricubic_periodic(spike, np.array([1.5 / 8.0, 1.5 / 8.0, 1.5 / 8.0]), smooth_limit=5.0e4))
    assert val == pytest.approx(0.0, abs=1e-6)


def test_config_strict_keys_presets_and_malformed_cif_charges(tmp_path: Path):
    for preset in ("co2", "co2_epm2", "ch4", "n2", "h2", "ar", "h2o", "nh3"):
        assert preset in PRESET_GUESTS
        g = load_guest(preset)
        assert len(g.real_sites()) >= 1

    custom_yaml = tmp_path / "co.yaml"
    custom_yaml.write_text(
        yaml.safe_dump({
            "name": "co_custom",
            "sites": [
                {"symbol": "C", "Z": 6, "pos": [-0.6, 0.0, 0.0], "q": -0.02, "eps_K": 47.0, "sigma_A": 3.55},
                {"symbol": "O", "Z": 8, "pos": [0.5, 0.0, 0.0], "q": 0.02, "eps_K": 60.0, "sigma_A": 2.95},
            ],
        }),
        encoding="utf-8",
    )
    assert load_guest(guest_file=custom_yaml).name == "co_custom"

    with pytest.raises(ValueError, match="Unknown top-level"):
        config_from_dict({"bogus_key": 1})
    with pytest.raises(ValueError, match="Unknown key"):
        config_from_dict({"two_body": {"not_a_param": 2}})

    bad_cif = tmp_path / "bad_charge.cif"
    bad_cif.write_text(
        "\n".join([
            "data_test",
            "_cell_length_a 10.0",
            "_cell_length_b 10.0",
            "_cell_length_c 10.0",
            "_cell_angle_alpha 90.0",
            "_cell_angle_beta 90.0",
            "_cell_angle_gamma 90.0",
            "loop_",
            "_atom_site_label",
            "_atom_site_type_symbol",
            "_atom_site_fract_x",
            "_atom_site_fract_y",
            "_atom_site_fract_z",
            "_atom_site_charge",
            "Mg1 Mg 0.0 0.0 0.0 bad_tok",
            "O1 O 0.5 0.0 0.0 ?",
        ]) + "\n",
        encoding="utf-8",
    )
    atoms, charges, _ = load_framework_cif(bad_cif, use_charges=False)
    assert len(atoms) == 2
    assert charges is None


def test_end_to_end_distill_cache_invalidation_cv_and_derive(tmp_path: Path):
    cif = _write_cage_cif(tmp_path / "cage.cif", box=11.0)
    uc, _, _ = load_framework_cif(cif)
    guest = load_guest("co2")
    target = _Synthetic2BTarget(uc, (2, 2, 2), guest, residual_amp_K=-180.0)

    cfg_dict = {
        "seed": 1234,
        "framework": {"cif_path": str(cif), "supercell": "auto", "auto_min_r_cut_gg_A": 6.5},
        "guest": {"preset": "co2"},
        "one_body": {"n_samples": 48, "min_pool": 1000, "r_cut_A": 6.0, "r_on_A": 4.8},
        "two_body": {"enabled": True, "n_samples": 36, "cv_folds": 3, "lut_clip_K": 400.0},
        "grid": {"dims": [16, 16, 16]},
        "target": {"backend": "ase", "model": "synthetic_2b", "device": "cpu"},
        "output": {"cache_dir": str(tmp_path / "cache"), "verbose": False},
    }
    cfg_path = tmp_path / "run.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg_dict), encoding="utf-8")

    cfg = load_config(cfg_path)
    res1 = distill_from_config(cfg, target=target)
    assert not res1["cache_hit"]
    assert res1["summary"]["supercell"] == [2, 2, 2]
    assert res1["grids_u_lj"].shape == (2, 16, 16, 16)
    assert res1["gg_com_lut_K"].shape == (128,)
    cv = res1["summary"]["cv_2b"]
    assert cv is not None and cv["n_folds"] == 3
    assert math.isfinite(cv["mae_mean_kJ_mol"]) and math.isfinite(cv["rmse_mean_kJ_mol"])

    calls_after_first = target.calls
    # Identical YAML -> cache hit (zero target evaluations)
    res_hit = distill_from_config(load_config(cfg_path), target=target)
    assert res_hit["cache_hit"]
    assert res_hit["distill_sha256"] == res1["distill_sha256"]
    assert target.calls == calls_after_first

    # Changing lut_clip_K, s_lj_bounds, or n_1b must produce distinct cache keys (cache miss)
    for mutate in (
        lambda d: d["two_body"].__setitem__("lut_clip_K", 80.0),
        lambda d: d["two_body"].__setitem__("s_lj_bounds", [0.40, 1.80]),
        lambda d: d["one_body"].__setitem__("n_samples", 40),
    ):
        d_mod = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        mutate(d_mod)
        d_mod["two_body"]["cv_folds"] = 0
        res_mod = distill_from_config(config_from_dict(d_mod), target=target)
        assert not res_mod["cache_hit"]
        assert res_mod["distill_sha256"] != res1["distill_sha256"]

    # Derive bit-identical 1B-only cache without calling target
    calls_before_derive = target.calls
    res_1b = derive_only_1b_cache(res1["cache_npz_path"])
    assert target.calls == calls_before_derive
    assert np.array_equal(res_1b["grids_u_lj"], res1["grids_u_lj"])
    assert np.all(res_1b["gg_com_lut_K"] == 0.0)
    assert res_1b["gg_lj_scale"] == 1.0 and res_1b["gg_q_scale"] == 1.0
    assert res_1b["summary"]["only_1b"] is True

    # DistilledPotential evaluation + unit conversion + eval_ase periodic unwrap + rigidity guard
    pot = DistilledPotential.from_cache(res1["cache_npz_path"])
    state = {
        "N": 2,
        "cx": np.array([5.5, 9.4]),
        "cy": np.array([5.5, 5.5]),
        "cz": np.array([5.5, 5.5]),
        "qw": np.array([1.0, math.cos(0.4)]),
        "qx": np.array([0.0, 0.0]),
        "qy": np.array([0.0, math.sin(0.4)]),
        "qz": np.array([0.0, 0.0]),
    }
    u_K, ov = pot.eval_state(state, unit="K")
    u_kJ, _ = pot.eval_state(state, unit="kJ/mol")
    u_eV, _ = pot.eval_state(state, unit="eV")
    assert not ov and math.isfinite(u_K)
    assert u_kJ == pytest.approx(u_K * K_TO_KJMOL, rel=1e-12)
    assert u_eV == pytest.approx(u_K / EV_TO_K, rel=1e-12)

    fw_super = uc.repeat((2, 2, 2))
    g_pos = state_site_positions(state, pot.guest, real_only=True).reshape(-1, 3)
    # Shift one atom across the supercell boundary to verify periodic unwrapping in eval_ase
    g_pos[1, 0] -= 22.0
    combined = fw_super + Atoms(["C", "O", "O"] * 2, positions=g_pos)
    u_ase, ov_ase = pot.eval_ase(combined, unit="K")
    assert not ov_ase
    assert u_ase == pytest.approx(u_K, abs=1e-5)

    # Distorting a guest bond triggers rigidity error
    bad_combined = combined.copy()
    bad_combined.positions[len(fw_super) + 1, 0] += 0.35
    with pytest.raises(ValueError, match="rigid geometry"):
        pot.eval_ase(bad_combined)

    # Exporters (CSV + Gaussian .cube verified via ASE's cube reader)
    csv_path = export_2b_csv(res1["cache_npz_path"], tmp_path / "lut.csv")
    with csv_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 128
    assert float(rows[60]["delta_u_kJ_mol"]) == pytest.approx(float(rows[60]["delta_u_K"]) * K_TO_KJMOL, abs=1e-5)

    cube_path = export_1b_cube(res1["cache_npz_path"], channel=0, out_cube=tmp_path / "ch0.cube", unit="kJ/mol")
    with cube_path.open("r", encoding="utf-8") as f:
        cube = read_cube(f)
    assert cube["data"].shape == (16, 16, 16)
    expected_cube = np.transpose(res1["grids_u_lj"][0].astype(np.float64) * K_TO_KJMOL, (2, 1, 0))
    assert np.allclose(cube["data"], expected_cube, rtol=1e-4, atol=1e-3)


def test_small_supercell_and_coarse_grid_warnings_and_cli_ase(tmp_path: Path):
    cif = _write_cage_cif(tmp_path / "small.cif", box=8.0)  # 0.48 * 8.0 = 3.84 A < 4.5 A
    uc, _, _ = load_framework_cif(cif)
    guest = load_guest("ar")
    from ase.calculators.lj import LennardJones

    target = ASECalculatorTarget(
        LennardJones(epsilon=0.01, sigma=3.0, rc=3.8),
        uc_atoms=uc,
        supercell=(1, 1, 1),
        guest=guest,
    )
    cfg = DistillConfig(seed=99)
    cfg.framework.cif_path = str(cif)
    cfg.framework.supercell = (1, 1, 1)
    cfg.guest.preset = "ar"
    cfg.one_body.n_samples = 24
    cfg.one_body.min_pool = 400
    cfg.one_body.r_cut_A = 4.5
    cfg.one_body.r_on_A = 3.5
    cfg.two_body.n_samples = 16
    cfg.grid.spacing_A = 0.11
    cfg.grid.min_grid_dim = 12
    cfg.grid.max_grid_dim = 16  # 8.0 / 16 = 0.50 A > 0.13 A -> triggers coarse grid warning with MB
    cfg.grid.warn_spacing_A = 0.13
    cfg.target.backend = "ase"
    cfg.output.cache_dir = str(tmp_path / "warn_cache")
    cfg.output.verbose = False

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = distill_from_config(cfg, target=target)
    msgs = [str(w.message) for w in caught]
    assert any("Recommended minimum supercell" in m for m in msgs)
    assert any("MB" in m and "grid spacing" in m for m in msgs)

    cfg.two_body.strict_supercell = True
    with pytest.raises(ValueError, match="Recommended minimum supercell"):
        distill_from_config(cfg, target=target)

    # CLI round-trip with ASE factory
    cli_cfg = tmp_path / "cli_ase.yaml"
    assert cli.main(["init-config", str(cli_cfg), "--backend", "ase"]) == 0
    assert cli.main(["inspect", res["cache_npz_path"]]) == 0
    assert cli.main(["export-2b", res["cache_npz_path"], str(tmp_path / "cli_lut.csv")]) == 0
    assert cli.main(["export-cube", res["cache_npz_path"], str(tmp_path / "cli_ch0.cube")]) == 0
    assert cli.main(["derive-1b", res["cache_npz_path"], "--cache-dir", str(tmp_path / "d1b")]) == 0


def test_eval_ase_nonlinear_guest_h2o(tmp_path: Path):
    cif = _write_cage_cif(tmp_path / "cage_w.cif", box=11.0)
    uc, _, _ = load_framework_cif(cif)
    guest = load_guest("h2o")
    target = _Synthetic2BTarget(uc, (2, 2, 2), guest, residual_amp_K=-50.0)
    res = distill(
        cif_path=cif,
        guest=guest,
        target=target,
        supercell=(2, 2, 2),
        cache_dir=tmp_path / "cache_w",
        only_1b=True,
        n_1b=28,
        grid_dims=(12, 12, 12),
        verbose=False,
    )
    pot = DistilledPotential.from_cache(res["cache_npz_path"])
    q = np.array([0.5, 0.5, -0.5, 0.5], dtype=np.float64)
    state = {
        "N": 1,
        "cx": np.array([5.5]),
        "cy": np.array([6.0]),
        "cz": np.array([5.2]),
        "qw": np.array([q[0]]),
        "qx": np.array([q[1]]),
        "qy": np.array([q[2]]),
        "qz": np.array([q[3]]),
    }
    u_st, ov_st = pot.eval_state(state, unit="kJ/mol")
    assert not ov_st
    g_pos = state_site_positions(state, pot.guest, real_only=True).reshape(3, 3)
    combined = uc.repeat((2, 2, 2)) + Atoms(["O", "H", "H"], positions=g_pos)
    u_ase, ov_ase = pot.eval_ase(combined, unit="kJ/mol")
    assert not ov_ase
    assert u_ase == pytest.approx(u_st, abs=1e-5)


def test_batch_fw_overlap_matches_scalar_triclinic():
    from mof_distill.analysis import _batch_fw_overlap_mask

    H = np.array([[6.2, 0.0, 0.0], [4.9, 3.8, 0.0], [2.4, 2.7, 4.1]])
    inv_H = np.linalg.inv(H)
    fw_frac = np.array([[0.0, 0.0, 0.0], [0.4, 0.6, 0.5]])
    site_Z = np.array([0, 6, 1])
    rule = HardCoreRule(fw_h_A=1.20, fw_heavy_A=1.48, gg_A=0.50, virtual_sites_excluded=True)
    rng = np.random.default_rng(123)
    site_pos = rng.random((100, 3, 3)) @ H
    got = _batch_fw_overlap_mask(site_pos, site_Z, fw_frac, H, inv_H, rule, atom_chunk=8)
    ref = np.array(
        [check_mol_fw_hard_core(site_pos[i], site_Z, fw_frac, H, inv_H, rule) for i in range(100)],
        dtype=bool,
    )
    assert np.array_equal(got, ref)


def test_widom_analytical_and_zero_legal(tmp_path: Path):
    u0_kj = -10.0
    u0_K = u0_kj / K_TO_KJMOL
    T_K = 300.0
    pot_empty = DistilledPotential(
        grids_u_lj=np.full((1, 8, 8, 8), u0_K, dtype=np.float32),
        gg_com_lut_K=np.zeros(16, dtype=np.float32),
        gg_lj_scale=1.0,
        gg_q_scale=1.0,
        gg_lut_rmin_A=2.0,
        gg_lut_rmax_A=5.0,
        r_cut_gg_A=5.0,
        dsf_alpha=0.20,
        H_unit=np.diag([10.0, 10.0, 10.0]),
        supercell=(1, 1, 1),
        fw_unit_frac=np.zeros((0, 3), dtype=np.float64),
        fw_unit_Z=np.zeros(0, dtype=np.int32),
        guest=load_guest("ar"),
        hard_core=HardCoreRule(),
    )
    res = widom_insertion(pot_empty, temperature_K=T_K, n_trials=500, n_blocks=5, seed=7)
    u0_f32_K = float(np.float32(u0_K))
    assert res["n_legal"] == 500
    assert res["kh_dimensionless"] == pytest.approx(math.exp(-u0_f32_K / T_K), rel=1e-6)
    assert res["qst0_kJ_mol"] == pytest.approx((T_K - u0_f32_K) * K_TO_KJMOL, abs=1e-4)
    assert res["kh_mol_kg_pa"] is None

    # Huge hard-core radius rejects all trials cleanly
    pot_blocked = DistilledPotential(
        grids_u_lj=np.zeros((1, 8, 8, 8), dtype=np.float32),
        gg_com_lut_K=np.zeros(16, dtype=np.float32),
        gg_lj_scale=1.0,
        gg_q_scale=1.0,
        gg_lut_rmin_A=2.0,
        gg_lut_rmax_A=5.0,
        r_cut_gg_A=5.0,
        dsf_alpha=0.20,
        H_unit=np.diag([10.0, 10.0, 10.0]),
        supercell=(1, 1, 1),
        fw_unit_frac=np.array([[0.5, 0.5, 0.5]]),
        fw_unit_Z=np.array([12], dtype=np.int32),
        guest=load_guest("ar"),
        hard_core=HardCoreRule(fw_heavy_A=12.0),
    )
    res_blk = widom_insertion(pot_blocked, temperature_K=T_K, n_trials=200, n_blocks=4, seed=1)
    assert res_blk["n_legal"] == 0
    assert res_blk["kh_mol_kg_pa"] == 0.0
    assert res_blk["qst0_kJ_mol"] is None


def test_widom_sample_sites_and_compare_cli(tmp_path: Path):
    import json
    from ase.io import read as ase_read

    cif = _write_cage_cif(tmp_path / "cage_a.cif", box=11.0)
    uc, _, _ = load_framework_cif(cif)
    guest = load_guest("co2")
    t_a = _Synthetic2BTarget(uc, (2, 2, 2), guest, residual_amp_K=-120.0)
    res_a = distill(
        cif_path=cif,
        guest=guest,
        target=t_a,
        supercell=(2, 2, 2),
        cache_dir=tmp_path / "c_a",
        only_1b=False,
        n_1b=32,
        n_2b=24,
        grid_dims=(12, 12, 12),
        seed=5,
        verbose=False,
    )
    p_a = Path(res_a["cache_npz_path"])

    # Create a shifted copy B (+2.5 kJ/mol on 1B grids, +1.0 kJ/mol on LUT)
    p_b = tmp_path / "c_b" / "shifted.npz"
    p_b.parent.mkdir(parents=True, exist_ok=True)
    shift_1b_K = 2.5 / K_TO_KJMOL
    shift_2b_K = 1.0 / K_TO_KJMOL
    np.savez(
        p_b,
        grids_u_lj=(res_a["grids_u_lj"].astype(np.float64) - shift_1b_K).astype(np.float32),
        gg_com_lut_K=(res_a["gg_com_lut_K"].astype(np.float64) - shift_2b_K).astype(np.float32),
    )
    p_b.with_suffix(".json").write_text(p_a.with_suffix(".json").read_text(encoding="utf-8"), encoding="utf-8")

    # Widom CLI + JSON output + unit identity (1 mol/(kg*Pa) == 1e5 mmol/(g*bar))
    w_json = tmp_path / "widom.json"
    assert cli.main(["widom", str(p_a), "-T", "298.15", "-n", "1200", "--blocks", "4", "--out-json", str(w_json)]) == 0
    w_data = json.loads(w_json.read_text(encoding="utf-8"))
    assert w_data["n_legal"] > 0
    assert w_data["kh_mmol_g_bar"] == pytest.approx(w_data["kh_mol_kg_pa"] * 1.0e5, rel=1e-12)
    assert math.isfinite(w_data["qst0_kJ_mol"])

    # sample-sites CLI: multi-frame extxyz and auto-numbered single-frame CIFs, sorted & separated
    extxyz = tmp_path / "cands.extxyz"
    assert cli.main(["sample-sites", str(p_a), "-k", "5", "-n", "2000", "--min-sep", "2.0", "-o", str(extxyz)]) == 0
    frames = ase_read(str(extxyz), index=":")
    assert len(frames) == 5
    energies = [f.info["u_1b_kJ_mol"] for f in frames]
    assert energies == sorted(energies)

    cif_out = tmp_path / "cifs" / "site.cif"
    sites = sample_adsorption_sites(p_a, top_k=3, n_trials=2000, min_sep_A=2.0, seed=0, out_path=cif_out)
    assert len(sites["written_files"]) == 3
    assert all(Path(fp).is_file() for fp in sites["written_files"])
    H_u = np.asarray(uc.get_cell(), dtype=np.float64)
    fracs = np.array([c["center_frac"] for c in sites["candidates"]])
    for i in range(len(fracs)):
        for j in range(i + 1, len(fracs)):
            d2 = float(mic_min_r2_frac_exact(fracs[i] - fracs[j], H_u, r_cut=2.0))
            assert math.sqrt(d2) >= 2.0 - 1e-9

    # compare CLI + self-comparison + exact shift check
    self_cmp = compare_caches(p_a, p_a, energy_cutoff_kJ_mol=1e6)
    assert all(ch["mae_kJ_mol"] == 0.0 for ch in self_cmp["channels"])

    c_json = tmp_path / "cmp.json"
    assert cli.main(["compare", str(p_a), str(p_b), "--energy-cutoff", "1e6", "--out-json", str(c_json)]) == 0
    c_data = json.loads(c_json.read_text(encoding="utf-8"))
    for ch in c_data["channels"]:
        assert ch["mean_diff_kJ_mol"] == pytest.approx(2.5, abs=1e-2)
        assert ch["mae_kJ_mol"] == pytest.approx(2.5, abs=1e-2)
    assert c_data["two_body"]["lut_diff"]["mean_diff_kJ_mol"] == pytest.approx(1.0, abs=1e-2)

    # Shape mismatch must raise
    p_bad = tmp_path / "c_bad" / "bad.npz"
    p_bad.parent.mkdir(parents=True, exist_ok=True)
    np.savez(p_bad, grids_u_lj=np.zeros((2, 8, 8, 8), dtype=np.float32), gg_com_lut_K=np.zeros(128, dtype=np.float32))
    p_bad.with_suffix(".json").write_text(p_a.with_suffix(".json").read_text(encoding="utf-8"), encoding="utf-8")
    with pytest.raises(ValueError, match="different shapes"):
        compare_caches(p_a, p_bad)

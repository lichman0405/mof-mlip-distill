"""Lightweight post-distillation analysis helpers (Widom insertion, site search, cache comparison)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple, Union
import numpy as np

from ._utils import K_TO_KJMOL
from .distill import eval_deployed_2b_lut, load_distill_cache
from .evaluator import DistilledPotential
from .guests import GuestSpec
from .hard_core import (
    HardCoreRule,
    cell_perp_widths,
    image_shifts_frac,
    mic_min_r2_frac_exact,
    quat_rotate_batch,
)

_R_J_MOL_K = 8.31446261815324
_N_AVOGADRO = 6.02214076e23
_SINGLE_FRAME_SUFFIXES = {".cif", ".vasp", ".poscar"}


def _as_potential(
    pot_or_path: Union[DistilledPotential, str, Path, Mapping[str, Any]],
    cif_path: Optional[Union[str, Path]] = None,
    guest: Optional[Union[str, GuestSpec]] = None,
) -> DistilledPotential:
    if isinstance(pot_or_path, DistilledPotential):
        return pot_or_path
    return DistilledPotential.from_cache(pot_or_path, cif_path=cif_path, guest=guest)


def _uniform_quats(rng: np.random.Generator, n: int) -> np.ndarray:
    u1 = rng.random(n)
    u2 = (2.0 * math.pi) * rng.random(n)
    u3 = (2.0 * math.pi) * rng.random(n)
    s1 = np.sqrt(np.maximum(0.0, 1.0 - u1))
    s2 = np.sqrt(np.maximum(0.0, u1))
    return np.stack([s2 * np.cos(u3), s1 * np.sin(u2), s1 * np.cos(u2), s2 * np.sin(u3)], axis=1)


def _sample_unit_poses(
    pot: DistilledPotential,
    n: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample ``n`` uniform rigid poses inside the unit cell -> ``(centers, quats, site_pos)``."""
    centers = rng.random((n, 3)) @ pot.H_unit
    local_xyz = pot.guest.all_local_positions()
    if pot.guest.is_isotropic:
        quats = np.tile(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float64), (n, 1))
        offsets = np.broadcast_to(local_xyz[None, :, :], (n, len(local_xyz), 3))
    else:
        quats = _uniform_quats(rng, n)
        offsets = quat_rotate_batch(quats, local_xyz)
    return centers, quats, centers[:, None, :] + offsets


def _batch_fw_overlap_mask(
    site_pos: np.ndarray,
    site_Z: np.ndarray,
    fw_unit_frac: np.ndarray,
    H_unit: np.ndarray,
    inv_H_unit: np.ndarray,
    rule: HardCoreRule,
    perp_unit: Optional[np.ndarray] = None,
    atom_chunk: int = 1024,
) -> np.ndarray:
    """Vectorized exact periodic MIC framework hard-core overlap mask for ``site_pos (M, S, 3)``."""
    m = int(site_pos.shape[0])
    if m == 0 or len(fw_unit_frac) == 0 or site_pos.shape[1] == 0:
        return np.zeros(m, dtype=bool)
    z_arr = np.asarray(site_Z, dtype=np.int32)
    active = (z_arr > 0) if rule.virtual_sites_excluded else np.ones(len(z_arr), dtype=bool)
    if not np.any(active):
        return np.zeros(m, dtype=bool)
    radii = np.where(z_arr[active] == 1, float(rule.fw_h_A), float(rule.fw_heavy_A))
    max_r = float(np.max(radii))
    if max_r <= 0.0:
        return np.zeros(m, dtype=bool)

    radii2 = radii * radii  # (S_act,)
    n_act = len(radii2)
    perp = cell_perp_widths(H_unit, inv_H_unit) if perp_unit is None else perp_unit
    shifts_cart = image_shifts_frac(perp, max_r) @ H_unit
    n_fw = len(fw_unit_frac)
    mol_chunk = max(16, int(atom_chunk * 64 // max(1, n_act * n_fw)))

    act_pos = site_pos[:, active, :]
    overlapped = np.zeros(m, dtype=bool)
    for s0 in range(0, m, mol_chunk):
        s1 = min(m, s0 + mol_chunk)
        frac = act_pos[s0:s1] @ inv_H_unit  # (B, S_act, 3)
        df = frac[:, :, None, :] - fw_unit_frac[None, None, :, :]
        df -= np.floor(df + 0.5)
        dr0 = df @ H_unit
        hit = np.zeros(s1 - s0, dtype=bool)
        for sv in shifts_cart:
            alive = ~hit
            if not np.any(alive):
                break
            dr = dr0[alive] + sv.reshape(1, 1, 1, 3)
            r2 = np.einsum("bsfi,bsfi->bsf", dr, dr)
            hit[alive] = np.any(r2 < radii2[None, :, None], axis=(1, 2))
        overlapped[s0:s1] = hit
    return overlapped


def _eval_batch_1b_K(pot: DistilledPotential, site_pos: np.ndarray) -> np.ndarray:
    """Sum tricubic 1B grid energy (Kelvin) across all active guest channels for ``site_pos (M, S, 3)``."""
    u = np.zeros(site_pos.shape[0], dtype=np.float64)
    for s_idx, site in enumerate(pot.guest.sites):
        ch = int(site.lj_type)
        if 0 <= ch < pot.n_channels:
            u += pot.eval_1b_points(site_pos[:, s_idx, :], channel=ch, unit="K")
    return u


def _boltzmann_stats(u_legal_K: np.ndarray, n_trials: int, T_K: float) -> Tuple[float, Optional[float], Optional[float]]:
    """Return ``(mean_exp_minus_beta_u, boltz_avg_u_K, min_u_K)`` using overflow-safe shifting."""
    if len(u_legal_K) == 0 or n_trials <= 0:
        return 0.0, None, None
    u_min = float(np.min(u_legal_K))
    w = np.exp(-(u_legal_K - u_min) / T_K)
    w_sum = float(np.sum(w))
    u_avg = float(np.sum(w * u_legal_K) / w_sum)
    log_mean = math.log(w_sum) - (u_min / T_K) - math.log(float(n_trials))
    if log_mean > 709.0:
        mean_boltz = float("inf")
    elif log_mean < -745.0:
        mean_boltz = 0.0
    else:
        mean_boltz = math.exp(log_mean)
    return mean_boltz, u_avg, u_min


def widom_insertion(
    pot_or_path: Union[DistilledPotential, str, Path, Mapping[str, Any]],
    temperature_K: float = 298.15,
    n_trials: int = 50_000,
    n_blocks: int = 5,
    seed: int = 0,
    batch_size: int = 8192,
    cif_path: Optional[Union[str, Path]] = None,
    guest: Optional[Union[str, GuestSpec]] = None,
) -> Dict[str, Any]:
    """Estimate Henry coefficient ``K_H`` and zero-loading isosteric heat ``Q_st^0`` by Widom insertion.

    Uses exact continuous-coordinate periodic hard-core screening followed by vectorized 4-point
    periodic Lagrange tricubic lookup on the distilled 1B unit-cell grids.
    """
    from ase.data import atomic_masses

    T_K = float(temperature_K)
    total_trials = int(n_trials)
    blocks_n = int(n_blocks)
    if T_K <= 0.0 or not math.isfinite(T_K):
        raise ValueError(f"temperature_K must be positive and finite; got {temperature_K!r}.")
    if total_trials < 1:
        raise ValueError(f"n_trials must be >= 1; got {n_trials!r}.")
    if blocks_n < 1:
        raise ValueError(f"n_blocks must be >= 1; got {n_blocks!r}.")
    blocks_n = min(blocks_n, total_trials)

    pot = _as_potential(pot_or_path, cif_path=cif_path, guest=guest)
    vol_A3 = abs(float(np.linalg.det(pot.H_unit)))
    if vol_A3 <= 0.0:
        raise ValueError("Unit-cell volume must be positive.")
    mass_amu = float(sum(atomic_masses[int(z)] for z in pot.fw_unit_Z))
    rho_kg_m3 = (mass_amu * 1.0e-3 / _N_AVOGADRO) / (vol_A3 * 1.0e-30) if mass_amu > 0.0 else None

    site_Z = pot.guest.all_atomic_numbers()
    rng = np.random.default_rng(int(seed))

    base_b = total_trials // blocks_n
    rem_b = total_trials % blocks_n
    block_sizes = [base_b + (1 if i < rem_b else 0) for i in range(blocks_n)]

    all_legal_chunks: List[np.ndarray] = []
    block_records: List[Dict[str, Any]] = []
    chunk = max(256, int(batch_size))

    for b_idx, b_trials in enumerate(block_sizes):
        b_chunks: List[np.ndarray] = []
        done = 0
        while done < b_trials:
            m = min(chunk, b_trials - done)
            _, _, sp = _sample_unit_poses(pot, m, rng)
            ov = _batch_fw_overlap_mask(
                sp, site_Z, pot.fw_unit_frac, pot.H_unit, pot.inv_H_unit, pot.hard_core, perp_unit=pot.perp_unit
            )
            if not np.all(ov):
                u_k = _eval_batch_1b_K(pot, sp[~ov])
                b_chunks.append(u_k)
            done += m
        u_b = np.concatenate(b_chunks) if b_chunks else np.zeros(0, dtype=np.float64)
        if len(u_b) > 0:
            all_legal_chunks.append(u_b)
        mb_b, uavg_b, _ = _boltzmann_stats(u_b, b_trials, T_K)
        kh_pa_b = (mb_b / (rho_kg_m3 * _R_J_MOL_K * T_K)) if (rho_kg_m3 is not None and rho_kg_m3 > 0.0) else None
        qst_b = ((T_K - uavg_b) * K_TO_KJMOL) if uavg_b is not None else None
        block_records.append({
            "block": b_idx,
            "n_trials": int(b_trials),
            "n_legal": int(len(u_b)),
            "kh_dimensionless": float(mb_b),
            "kh_mol_kg_pa": None if kh_pa_b is None else float(kh_pa_b),
            "kh_mmol_g_bar": None if kh_pa_b is None else float(kh_pa_b * 1.0e5),
            "qst0_kJ_mol": None if qst_b is None else float(qst_b),
        })

    u_all = np.concatenate(all_legal_chunks) if all_legal_chunks else np.zeros(0, dtype=np.float64)
    mean_boltz, u_avg_K, u_min_K = _boltzmann_stats(u_all, total_trials, T_K)
    kh_pa = (mean_boltz / (rho_kg_m3 * _R_J_MOL_K * T_K)) if (rho_kg_m3 is not None and rho_kg_m3 > 0.0) else None
    qst0 = ((T_K - u_avg_K) * K_TO_KJMOL) if u_avg_K is not None else None

    def _sem(vals: List[Optional[float]]) -> Optional[float]:
        finite = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
        if len(finite) < 2:
            return None
        return float(np.std(np.asarray(finite, dtype=np.float64), ddof=1) / math.sqrt(len(finite)))

    kh_pa_sem = _sem([b["kh_mol_kg_pa"] for b in block_records]) if kh_pa is not None else None
    kh_dim_sem = _sem([b["kh_dimensionless"] for b in block_records])
    qst0_sem = _sem([b["qst0_kJ_mol"] for b in block_records])

    return {
        "guest_name": pot.guest.name,
        "distill_sha256": pot.meta.get("distill_sha256"),
        "temperature_K": T_K,
        "n_trials": total_trials,
        "n_legal": int(len(u_all)),
        "legal_fraction": float(len(u_all) / total_trials),
        "n_blocks": blocks_n,
        "seed": int(seed),
        "unit_cell_volume_A3": vol_A3,
        "framework_density_kg_m3": rho_kg_m3,
        "min_energy_kJ_mol": None if u_min_K is None else float(u_min_K * K_TO_KJMOL),
        "avg_energy_kJ_mol": None if u_avg_K is None else float(u_avg_K * K_TO_KJMOL),
        "kh_dimensionless": float(mean_boltz),
        "kh_dimensionless_sem": kh_dim_sem,
        "kh_mol_kg_pa": None if kh_pa is None else float(kh_pa),
        "kh_mol_kg_pa_sem": kh_pa_sem,
        "kh_mmol_g_bar": None if kh_pa is None else float(kh_pa * 1.0e5),
        "kh_mmol_g_bar_sem": None if kh_pa_sem is None else float(kh_pa_sem * 1.0e5),
        "qst0_kJ_mol": None if qst0 is None else float(qst0),
        "qst0_kJ_mol_sem": qst0_sem,
        "blocks": block_records,
    }


def _write_candidate_frames(frames: List[Any], out_path: Union[str, Path]) -> List[str]:
    from ase.io import write as ase_write

    dst = Path(out_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not frames:
        raise ValueError("No clash-free adsorption sites were found; nothing to write.")
    if dst.suffix.lower() in _SINGLE_FRAME_SUFFIXES and len(frames) > 1:
        written: List[str] = []
        width = max(2, len(str(len(frames))))
        for idx, frame in enumerate(frames, start=1):
            fp = dst.with_name(f"{dst.stem}_{idx:0{width}d}{dst.suffix}")
            ase_write(str(fp), frame)
            written.append(str(fp))
        return written
    ase_write(str(dst), frames)
    return [str(dst)]


def sample_adsorption_sites(
    pot_or_path: Union[DistilledPotential, str, Path, Mapping[str, Any]],
    top_k: int = 10,
    n_trials: int = 20_000,
    min_sep_A: float = 1.5,
    seed: int = 0,
    batch_size: int = 8192,
    out_path: Optional[Union[str, Path]] = None,
    cif_path: Optional[Union[str, Path]] = None,
    guest: Optional[Union[str, GuestSpec]] = None,
) -> Dict[str, Any]:
    """Sample uniform rigid unit-cell poses and keep up to ``top_k`` distinct lowest-energy sites.

    Distinctness enforces exact periodic minimum-image center-of-mass separation ``>= min_sep_A``
    inside the unit cell. When ``out_path`` is set, writes all candidate structures (numbering files
    automatically for single-frame formats such as ``.cif`` or ``.vasp``).
    """
    from ase import Atoms

    k_want = int(top_k)
    total_trials = int(n_trials)
    sep = float(min_sep_A)
    if k_want < 1:
        raise ValueError(f"top_k must be >= 1; got {top_k!r}.")
    if total_trials < 1:
        raise ValueError(f"n_trials must be >= 1; got {n_trials!r}.")
    if sep < 0.0:
        raise ValueError(f"min_sep_A must be >= 0; got {min_sep_A!r}.")

    pot = _as_potential(pot_or_path, cif_path=cif_path, guest=guest)
    site_Z = pot.guest.all_atomic_numbers()
    real_mask = site_Z > 0
    guest_Z_real = site_Z[real_mask]
    rng = np.random.default_rng(int(seed))

    # Maintain a generous sorted shortlist per batch so memory stays bounded for huge n_trials.
    keep_cap = max(k_want * 200, 4096)
    pool_u: List[np.ndarray] = []
    pool_c: List[np.ndarray] = []
    pool_q: List[np.ndarray] = []
    pool_p: List[np.ndarray] = []
    n_legal_total = 0

    done = 0
    chunk = max(256, int(batch_size))
    while done < total_trials:
        m = min(chunk, total_trials - done)
        centers, quats, sp = _sample_unit_poses(pot, m, rng)
        ov = _batch_fw_overlap_mask(
            sp, site_Z, pot.fw_unit_frac, pot.H_unit, pot.inv_H_unit, pot.hard_core, perp_unit=pot.perp_unit
        )
        ok = ~ov
        n_ok = int(np.sum(ok))
        if n_ok > 0:
            n_legal_total += n_ok
            sp_ok = sp[ok]
            u_ok = _eval_batch_1b_K(pot, sp_ok)
            c_ok = centers[ok]
            q_ok = quats[ok]
            if n_ok > keep_cap:
                sel = np.argpartition(u_ok, keep_cap)[:keep_cap]
                u_ok, c_ok, q_ok, sp_ok = u_ok[sel], c_ok[sel], q_ok[sel], sp_ok[sel]
            pool_u.append(u_ok)
            pool_c.append(c_ok)
            pool_q.append(q_ok)
            pool_p.append(sp_ok[:, real_mask, :])
        done += m

    fw_uc = Atoms(numbers=pot.fw_unit_Z, scaled_positions=pot.fw_unit_frac, cell=pot.H_unit, pbc=True)
    candidates: List[Dict[str, Any]] = []
    frames: List[Any] = []
    sha = pot.meta.get("distill_sha256", "")

    if pool_u:
        u_all = np.concatenate(pool_u)
        c_all = np.concatenate(pool_c)
        q_all = np.concatenate(pool_q)
        p_all = np.concatenate(pool_p)
        order = np.argsort(u_all)
        sep2 = sep * sep
        sel_fracs: List[np.ndarray] = []

        for idx in order:
            c_xyz = c_all[idx]
            c_frac = np.mod(c_xyz @ pot.inv_H_unit, 1.0)
            if sep > 0.0 and sel_fracs:
                df = np.asarray(sel_fracs, dtype=np.float64) - c_frac[None, :]
                r2 = mic_min_r2_frac_exact(df, pot.H_unit, sep, perp_widths=pot.perp_unit)
                if bool(np.any(r2 < sep2)):
                    continue
            rank = len(candidates) + 1
            u_k = float(u_all[idx])
            u_kj = u_k * K_TO_KJMOL
            frame = fw_uc + Atoms(numbers=guest_Z_real, positions=p_all[idx])
            frame.info["rank"] = rank
            frame.info["guest"] = pot.guest.name
            frame.info["u_1b_K"] = u_k
            frame.info["u_1b_kJ_mol"] = u_kj
            if sha:
                frame.info["source_sha256"] = str(sha)
            frames.append(frame)
            sel_fracs.append(c_frac)
            candidates.append({
                "rank": rank,
                "u_1b_K": u_k,
                "u_1b_kJ_mol": u_kj,
                "center_A": c_xyz.tolist(),
                "center_frac": c_frac.tolist(),
                "quat_wxyz": q_all[idx].tolist(),
                "atoms": frame,
            })
            if len(candidates) >= k_want:
                break

    written_files = _write_candidate_frames(frames, out_path) if (out_path is not None and frames) else []
    return {
        "guest_name": pot.guest.name,
        "distill_sha256": sha or None,
        "n_trials": total_trials,
        "n_legal": n_legal_total,
        "top_k_requested": k_want,
        "min_sep_A": sep,
        "seed": int(seed),
        "candidates": candidates,
        "written_files": written_files,
    }


def compare_caches(
    cache_a: Union[str, Path, Mapping[str, Any]],
    cache_b: Union[str, Path, Mapping[str, Any]],
    energy_cutoff_kJ_mol: float = 10.0,
) -> Dict[str, Any]:
    """Compare accessible-region 1B grids and deployed 2B residual LUTs between two distilled caches.

    Differences are reported as ``A - B`` in ``kJ/mol``.
    """
    ca = cache_a if isinstance(cache_a, Mapping) else load_distill_cache(cache_a)
    cb = cache_b if isinstance(cache_b, Mapping) else load_distill_cache(cache_b)
    ma = ca["summary"]
    mb = cb["summary"]

    ga = np.asarray(ca["grids_u_lj"], dtype=np.float64) * K_TO_KJMOL
    gb = np.asarray(cb["grids_u_lj"], dtype=np.float64) * K_TO_KJMOL
    if ga.shape != gb.shape:
        raise ValueError(f"Cannot compare 1B grids with different shapes: {ga.shape} vs {gb.shape}.")

    cutoff = float(energy_cutoff_kJ_mol)
    cmap_a = {int(c["channel"]): c["symbol"] for c in ma.get("channel_map", [])}
    channels: List[Dict[str, Any]] = []
    n_vox_total = int(ga[0].size)
    for ch in range(ga.shape[0]):
        va = ga[ch]
        vb = gb[ch]
        mask = (va <= cutoff) | (vb <= cutoff)
        n_sel = int(np.sum(mask))
        if n_sel == 0:
            channels.append({
                "channel": ch,
                "symbol": cmap_a.get(ch, f"ch{ch}"),
                "n_voxels": 0,
                "voxel_fraction": 0.0,
                "mean_diff_kJ_mol": None,
                "mae_kJ_mol": None,
                "rmse_kJ_mol": None,
                "max_abs_diff_kJ_mol": None,
                "pearson_r": None,
                "min_a_kJ_mol": float(np.min(va)),
                "min_b_kJ_mol": float(np.min(vb)),
            })
            continue
        xa = va[mask]
        xb = vb[mask]
        diff = xa - xb
        sa = float(np.std(xa))
        sb = float(np.std(xb))
        r_val = float(np.corrcoef(xa, xb)[0, 1]) if (n_sel >= 2 and sa > 1e-12 and sb > 1e-12) else None
        channels.append({
            "channel": ch,
            "symbol": cmap_a.get(ch, f"ch{ch}"),
            "n_voxels": n_sel,
            "voxel_fraction": float(n_sel / max(1, n_vox_total)),
            "mean_diff_kJ_mol": float(np.mean(diff)),
            "mae_kJ_mol": float(np.mean(np.abs(diff))),
            "rmse_kJ_mol": float(math.sqrt(np.mean(diff * diff))),
            "max_abs_diff_kJ_mol": float(np.max(np.abs(diff))),
            "pearson_r": r_val,
            "min_a_kJ_mol": float(np.min(va)),
            "min_b_kJ_mol": float(np.min(vb)),
        })

    r_lo = max(float(ca["gg_lut_rmin_A"]), float(cb["gg_lut_rmin_A"]))
    r_hi = min(float(ca["gg_lut_rmax_A"]), float(cb["gg_lut_rmax_A"]))
    if r_hi > r_lo:
        r_grid = np.linspace(r_lo, r_hi, 256, dtype=np.float64)
        la = eval_deployed_2b_lut(r_grid, ca["gg_com_lut_K"], ca["gg_lut_rmin_A"], ca["gg_lut_rmax_A"]) * K_TO_KJMOL
        lb = eval_deployed_2b_lut(r_grid, cb["gg_com_lut_K"], cb["gg_lut_rmin_A"], cb["gg_lut_rmax_A"]) * K_TO_KJMOL
        ld = la - lb
        lut_stats: Optional[Dict[str, Any]] = {
            "r_range_A": [r_lo, r_hi],
            "mean_diff_kJ_mol": float(np.mean(ld)),
            "mae_kJ_mol": float(np.mean(np.abs(ld))),
            "rmse_kJ_mol": float(math.sqrt(np.mean(ld * ld))),
            "max_abs_diff_kJ_mol": float(np.max(np.abs(ld))),
        }
    else:
        lut_stats = None

    same_structure = (
        ma.get("structure_sha256") is not None
        and ma.get("structure_sha256") == mb.get("structure_sha256")
    )
    same_guest = ma.get("guest_name") == mb.get("guest_name")

    return {
        "cache_a": {"sha256": ma.get("distill_sha256"), "model": ma.get("model"), "guest": ma.get("guest_name")},
        "cache_b": {"sha256": mb.get("distill_sha256"), "model": mb.get("model"), "guest": mb.get("guest_name")},
        "same_structure": bool(same_structure),
        "same_guest": bool(same_guest),
        "grid_shape": [int(x) for x in ga.shape],
        "energy_cutoff_kJ_mol": cutoff,
        "channels": channels,
        "two_body": {
            "gg_lj_scale_a": float(ca["gg_lj_scale"]),
            "gg_lj_scale_b": float(cb["gg_lj_scale"]),
            "gg_q_scale_a": float(ca["gg_q_scale"]),
            "gg_q_scale_b": float(cb["gg_q_scale"]),
            "lut_diff": lut_stats,
        },
    }

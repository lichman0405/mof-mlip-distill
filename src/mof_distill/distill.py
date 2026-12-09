"""On-the-fly 1B unit-cell energy grid + 2B pore-confined residual LUT distillation."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Mapping, Optional, Tuple, Union
import warnings
import numpy as np

from ._utils import (
    K_TO_KJMOL,
    KE_K,
    compute_grid_dims,
    hash_state_dict,
    load_framework_cif,
    recommend_min_supercell,
    resolve_supercell,
    resolve_torch_device,
    sha256_bytes,
    sha256_file,
    sha256_json_obj,
)
from .config import (
    DISTILL_VERSION,
    SCHEMA_NAME,
    DistillConfig,
    OneBodyConfig,
    TwoBodyConfig,
    load_config,
)
from .guests import GuestSpec, load_guest, make_distilled_guest_spec
from .hard_core import (
    HardCoreRule,
    cell_perp_widths,
    check_pair_gg_hard_core,
    mic_delta_cart_exact,
    min_periodic_distances_exact,
    quat_rotate_batch,
)
from .targets import BatchTarget, build_target_from_config

METAL_ATOMIC_NUMBERS = {
    3, 4, 11, 12, 13, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31,
    37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 55, 56,
    57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71,
    72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83,
}

_NONMETAL_1B_BOUNDS = {1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 34, 35, 53}


def assign_framework_environments(uc_atoms: Any, charges: Optional[np.ndarray] = None) -> Dict[str, Any]:
    """Automatically classify rigid unit-cell framework atoms by periodic first-shell coordination."""
    from ase.data import covalent_radii

    Z = np.asarray(uc_atoms.get_atomic_numbers(), dtype=np.int32)
    n = len(Z)
    H = np.asarray(uc_atoms.get_cell(), dtype=np.float64)
    inv_H = np.linalg.inv(H)
    frac = np.mod(np.asarray(uc_atoms.get_scaled_positions(), dtype=np.float64), 1.0)
    pos = frac @ H

    perp_w = cell_perp_widths(H, inv_H)
    max_rcov = float(np.max([covalent_radii[int(z)] for z in Z]))
    r_search = 2.0 * max_rcov + 0.40
    n_rep = [max(1, int(math.ceil(r_search / float(w)))) for w in perp_w]
    shifts_f = np.stack(
        np.meshgrid(
            np.arange(-n_rep[0], n_rep[0] + 1),
            np.arange(-n_rep[1], n_rep[1] + 1),
            np.arange(-n_rep[2], n_rep[2] + 1),
            indexing="ij",
        ),
        axis=-1,
    ).reshape(-1, 3)
    shift_vecs = shifts_f @ H

    df = frac[None, :, :] - frac[:, None, :]
    df -= np.round(df)
    dr0 = df @ H

    neighbors: List[List[int]] = [[] for _ in range(n)]
    r_cov_arr = np.array([float(covalent_radii[int(z)]) for z in Z], dtype=np.float64)
    thresh2 = (r_cov_arr[:, None] + r_cov_arr[None, :] + 0.35) ** 2
    is_metal = np.array([int(z) in METAL_ATOMIC_NUMBERS for z in Z], dtype=bool)
    both_metal = is_metal[:, None] & is_metal[None, :]

    for sv in shift_vecs:
        dr = dr0 + sv.reshape(1, 1, 3)
        r2 = np.sum(dr * dr, axis=-1)
        bonded = (r2 > 0.16) & (r2 < thresh2) & (~both_metal)
        ii, jj = np.nonzero(bonded)
        for i, j in zip(ii.tolist(), jj.tolist()):
            neighbors[i].append(int(Z[j]))

    sigs = [(int(Z[i]), tuple(sorted(neighbors[i]))) for i in range(n)]
    unique_sigs = sorted(set(sigs), key=lambda s: (s[0], len(s[1]), s[1]))
    sig_to_id = {s: idx for idx, s in enumerate(unique_sigs)}
    env_ids = np.array([sig_to_id[s] for s in sigs], dtype=np.int32)
    counts = np.bincount(env_ids, minlength=len(unique_sigs)).astype(np.float64)

    q_arr = np.zeros(n, dtype=np.float64) if charges is None else np.asarray(charges, dtype=np.float64)
    is_polar = np.abs(q_arr) >= 0.40
    active_mask = is_metal | is_polar
    if not np.any(active_mask):
        active_mask = Z > 1
    if not np.any(active_mask):
        active_mask = np.ones(n, dtype=bool)

    return {
        "env_ids": env_ids,
        "unique_sigs": unique_sigs,
        "env_counts": counts,
        "frac": frac,
        "pos": pos,
        "H_unit": H,
        "inv_H_unit": inv_H,
        "Z": Z,
        "active_mask": active_mask,
        "is_metal_mask": is_metal,
    }


def _rand_uniform_quats(rng: np.random.Generator, n: int) -> np.ndarray:
    """Sample ``n`` uniform unit quaternions on SO(3) (Shoemake algorithm), ``(w, x, y, z)``."""
    u1 = rng.random(n)
    u2 = (2.0 * math.pi) * rng.random(n)
    u3 = (2.0 * math.pi) * rng.random(n)
    s1 = np.sqrt(np.maximum(0.0, 1.0 - u1))
    s2 = np.sqrt(np.maximum(0.0, u1))
    return np.stack([s2 * np.cos(u3), s1 * np.sin(u2), s1 * np.cos(u2), s2 * np.sin(u3)], axis=1)


def _eval_unit_basis_torch(
    pts_cart: np.ndarray,
    site_chan_idx: Optional[np.ndarray],
    n_pts_per_mol: int,
    n_chan: int,
    guest_chan_q: np.ndarray,
    env_info: Dict[str, Any],
    ob_cfg: OneBodyConfig,
    device=None,
    chunk_pts: int = 8192,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate per-(channel, env) short-range radial basis and per-env periodic Ewald potential."""
    import torch

    use_dev = device if (device is not None and (device.type == "cpu" or torch.cuda.is_available())) else torch.device("cpu")
    r_cut = float(ob_cfg.r_cut_A)
    r_on = float(ob_cfg.r_on_A)
    ewald_alpha = float(ob_cfg.ewald_alpha)
    k_max = float(ob_cfg.k_max)
    mu_centers = np.asarray(ob_cfg.mu_centers_A, dtype=np.float64)
    sigma_rbf = float(ob_cfg.sigma_rbf_A)
    core_ref = float(ob_cfg.core_ref_A)
    core_min_r = float(ob_cfg.core_min_r_A)

    H_u = env_info["H_unit"]
    inv_H_u = env_info["inv_H_unit"]
    fw_frac = env_info["frac"]
    fw_pos_u = env_info["pos"]
    env_ids = env_info["env_ids"]
    n_env = len(env_info["unique_sigs"])
    vol_u = abs(float(np.linalg.det(H_u)))

    perp_w = cell_perp_widths(H_u, inv_H_u)
    n_rep = [max(1, int(math.ceil(r_cut / float(w))) + 1) for w in perp_w]
    shifts_f = np.stack(
        np.meshgrid(
            np.arange(-n_rep[0], n_rep[0] + 1),
            np.arange(-n_rep[1], n_rep[1] + 1),
            np.arange(-n_rep[2], n_rep[2] + 1),
            indexing="ij",
        ),
        axis=-1,
    ).reshape(-1, 3)
    shifts_cart = shifts_f @ H_u

    # Reciprocal-space Ewald half-sphere
    b_vecs = 2.0 * math.pi * inv_H_u.T
    nb = np.linalg.norm(b_vecs, axis=1)
    m_max = [int(math.ceil(k_max / max(1e-3, float(w)))) + 1 for w in nb]
    k_vecs: List[np.ndarray] = []
    k_w: List[float] = []
    inv_4a2 = 1.0 / (4.0 * ewald_alpha * ewald_alpha)
    pref = 2.0 * KE_K * (4.0 * math.pi / vol_u)
    kmax2 = k_max * k_max
    for mc in range(0, m_max[2] + 1):
        mb_min = 0 if mc == 0 else -m_max[1]
        for mb in range(mb_min, m_max[1] + 1):
            ma_min = 1 if (mc == 0 and mb == 0) else -m_max[0]
            for ma in range(ma_min, m_max[0] + 1):
                kv = ma * b_vecs[0] + mb * b_vecs[1] + mc * b_vecs[2]
                k2 = float(np.dot(kv, kv))
                if 1e-12 < k2 <= kmax2:
                    k_vecs.append(kv)
                    k_w.append(pref * math.exp(-k2 * inv_4a2) / k2)

    env_onehot = np.eye(n_env, dtype=np.float64)[env_ids]
    if k_vecs:
        k_arr = np.asarray(k_vecs, dtype=np.float64)
        kw_arr = np.asarray(k_w, dtype=np.float64)
        kr_fw = fw_pos_u @ k_arr.T
        W_C = kw_arr[:, None] * (np.cos(kr_fw).T @ env_onehot)
        W_S = kw_arr[:, None] * (np.sin(kr_fw).T @ env_onehot)
    else:
        k_arr = np.zeros((0, 3), dtype=np.float64)
        W_C = np.zeros((0, n_env), dtype=np.float64)
        W_S = np.zeros((0, n_env), dtype=np.float64)

    H_t = torch.tensor(H_u, device=use_dev, dtype=torch.float32)
    inv_H_t = torch.tensor(inv_H_u, device=use_dev, dtype=torch.float32)
    fw_f_t = torch.tensor(fw_frac, device=use_dev, dtype=torch.float32)
    sh_t = torch.tensor(shifts_cart, device=use_dev, dtype=torch.float32)
    env_oh_t = torch.tensor(env_onehot, device=use_dev, dtype=torch.float32)
    k_t = torch.tensor(k_arr, device=use_dev, dtype=torch.float32)
    WC_t = torch.tensor(W_C, device=use_dev, dtype=torch.float32)
    WS_t = torch.tensor(W_S, device=use_dev, dtype=torch.float32)
    mu_t = torch.tensor(mu_centers, device=use_dev, dtype=torch.float32)

    n_rad = 1 + len(mu_centers)
    M = len(pts_cart)
    out_rad = np.empty((M, n_env, n_rad), dtype=np.float32)
    out_phi = np.empty((M, n_env), dtype=np.float32)
    out_dmin = np.empty(M, dtype=np.float32)

    rc2 = r_cut * r_cut
    inv_span = 1.0 / max(1e-6, r_cut - r_on)
    inv_2sig2 = 1.0 / (2.0 * sigma_rbf * sigma_rbf)

    sh_chunk = 3
    sh_eff = min(sh_chunk, int(sh_t.shape[0]))
    max_pts_mem = max(128, int(24_000_000 // max(1, int(fw_f_t.shape[0]) * sh_eff * n_rad)))
    eff_chunk = min(int(chunk_pts), max_pts_mem)

    with torch.no_grad():
        for s0 in range(0, M, eff_chunk):
            s1 = min(M, s0 + eff_chunk)
            m_b = s1 - s0
            p_c = torch.tensor(pts_cart[s0:s1], device=use_dev, dtype=torch.float32)
            p_f = torch.remainder(p_c @ inv_H_t, 1.0)
            p_wrap = p_f @ H_t

            df0 = p_f[:, None, :] - fw_f_t[None, :, :]
            df0 = df0 - torch.round(df0)
            dr0 = df0 @ H_t

            if k_t.shape[0] > 0:
                kr_p = p_wrap @ k_t.T
                phi_acc = torch.cos(kr_p) @ WC_t + torch.sin(kr_p) @ WS_t
            else:
                phi_acc = torch.zeros((m_b, n_env), device=use_dev, dtype=torch.float32)

            rad_acc = torch.zeros((m_b, n_env, n_rad), device=use_dev, dtype=torch.float32)
            dmin_b = torch.full((m_b,), 1.0e6, device=use_dev, dtype=torch.float32)

            for k0 in range(0, sh_t.shape[0], sh_chunk):
                k1 = min(sh_t.shape[0], k0 + sh_chunk)
                dr = dr0.unsqueeze(1) + sh_t[k0:k1].view(1, -1, 1, 3)
                r2 = torch.sum(dr * dr, dim=-1)
                r2_loc_min = torch.min(r2.reshape(m_b, -1), dim=1).values
                dmin_b = torch.minimum(dmin_b, torch.sqrt(torch.clamp(r2_loc_min, min=1.0e-8)))

                mask = r2 < rc2
                if not torch.any(mask):
                    continue
                r = torch.sqrt(torch.clamp(r2, min=1.44))
                t_tap = torch.clamp((r - r_on) * inv_span, 0.0, 1.0)
                f_cut = torch.where(mask, 0.5 * (1.0 + torch.cos(math.pi * t_tap)), torch.zeros_like(r))

                phi_real = (KE_K * torch.erfc(ewald_alpha * r) / r) * mask.to(r.dtype)
                phi_acc = phi_acc + torch.sum(phi_real, dim=1) @ env_oh_t

                core = torch.pow(core_ref / torch.clamp(r, min=core_min_r), 12.0) * f_cut
                rad_acc[:, :, 0] += torch.sum(core, dim=1) @ env_oh_t

                diff_r = r.unsqueeze(-1) - mu_t.view(1, 1, 1, -1)
                g_val = torch.exp(-(diff_r * diff_r) * inv_2sig2) * f_cut.unsqueeze(-1)
                rad_acc[:, :, 1:] += torch.einsum("mnb,ne->meb", torch.sum(g_val, dim=1), env_oh_t)

            out_rad[s0:s1] = rad_acc.cpu().numpy()
            out_phi[s0:s1] = phi_acc.cpu().numpy()
            out_dmin[s0:s1] = dmin_b.cpu().numpy()

    if site_chan_idx is None:
        return out_rad, out_phi, out_dmin

    n_mol = M // n_pts_per_mol
    out_rad_m = np.zeros((n_mol, n_chan, n_env, n_rad), dtype=np.float64)
    out_phi_m = np.zeros((n_mol, n_env), dtype=np.float64)
    rad_r = out_rad.reshape(n_mol, n_pts_per_mol, n_env, n_rad)
    phi_r = out_phi.reshape(n_mol, n_pts_per_mol, n_env)
    dmin_r = out_dmin.reshape(n_mol, n_pts_per_mol)
    for s_idx in range(n_pts_per_mol):
        ch = int(site_chan_idx[s_idx])
        out_rad_m[:, ch, :, :] += rad_r[:, s_idx, :, :]
        out_phi_m += float(guest_chan_q[ch]) * phi_r[:, s_idx, :]
    return out_rad_m, out_phi_m, np.min(dmin_r, axis=1)


def unscaled_gg_pair_energy_K(
    pos_a: np.ndarray,
    quat_a: np.ndarray,
    pos_b: np.ndarray,
    quat_b: np.ndarray,
    H_super: np.ndarray,
    inv_H_super: np.ndarray,
    guest: GuestSpec,
    r_cut_gg: float,
    dsf_alpha: float = 0.20,
    hard_core: Optional[HardCoreRule] = None,
    perp_super: Optional[np.ndarray] = None,
    shifted_lj: bool = True,
) -> Tuple[float, float, float, bool]:
    """Compute unscaled ``(u_lj_K, u_q_K, r_com_A, overlap)`` for a rigid guest pair with exact MIC."""
    perp = cell_perp_widths(H_super, inv_H_super) if perp_super is None else perp_super
    max_rad = guest.max_radius_A()
    rc_hc = max(float(hard_core.gg_A), float(r_cut_gg)) if hard_core is not None else float(r_cut_gg)
    dm_vec, r2c_arr = mic_delta_cart_exact(pos_b - pos_a, H_super, inv_H_super, rc_hc, perp_widths=perp)
    dm = np.asarray(dm_vec, dtype=np.float64).reshape(3)
    r2c = float(r2c_arr)
    rc_com = math.sqrt(r2c)

    skip = rc_hc + 2.0 * max_rad
    if float(np.min(perp)) > 2.1 * skip and r2c > skip * skip:
        return 0.0, 0.0, rc_com, False

    lxyz = guest.all_local_positions()
    if guest.is_isotropic:
        oa = lxyz
        ob = lxyz
    else:
        oa = quat_rotate_batch(quat_a, lxyz)[0]
        ob = quat_rotate_batch(quat_b, lxyz)[0]

    if hard_core is not None:
        if check_pair_gg_hard_core(
            pos_a[None, :] + oa,
            pos_b[None, :] + ob,
            guest.all_atomic_numbers(),
            H_super,
            inv_H_super,
            hard_core,
            perp_super=perp,
        ):
            return 0.0, 0.0, rc_com, True

    if r2c > (float(r_cut_gg) + 2.0 * max_rad) ** 2:
        return 0.0, 0.0, rc_com, False

    rc = float(r_cut_gg)
    rc2 = rc * rc
    erfc_rc = math.erfc(dsf_alpha * rc)
    exp_rc = math.exp(-dsf_alpha * dsf_alpha * rc2)
    dsf_shift = erfc_rc / rc
    dsf_deriv = erfc_rc / rc2 + (2.0 * dsf_alpha / math.sqrt(math.pi)) * exp_rc / rc

    u_lj = 0.0
    u_q = 0.0
    n_s = len(guest.sites)
    for ia in range(n_s):
        sa = guest.sites[ia]
        for ib in range(n_s):
            sb = guest.sites[ib]
            has_lj = sa.eps_K > 0.0 and sb.eps_K > 0.0 and sa.sigma_A > 0.0 and sb.sigma_A > 0.0
            has_q = sa.q != 0.0 and sb.q != 0.0
            if not has_lj and not has_q:
                continue
            d = dm + ob[ib] - oa[ia]
            r2 = float(np.dot(d, d))
            if r2 >= rc2:
                continue
            if hard_core is None and r2 < 0.25:
                return 0.0, 0.0, rc_com, True
            r2_safe = max(r2, 1.0e-4)
            if has_lj:
                sig = 0.5 * (sa.sigma_A + sb.sigma_A)
                eps = math.sqrt(sa.eps_K * sb.eps_K)
                sr2 = (sig * sig) / r2_safe
                sr6 = sr2 * sr2 * sr2
                val_lj = 4.0 * eps * (sr6 * sr6 - sr6)
                if shifted_lj:
                    sc2 = (sig * sig) / rc2
                    sc6 = sc2 * sc2 * sc2
                    val_lj -= 4.0 * eps * (sc6 * sc6 - sc6)
                u_lj += val_lj
            if has_q:
                r = math.sqrt(r2_safe)
                u_q += KE_K * sa.q * sb.q * (math.erfc(dsf_alpha * r) / r - dsf_shift + dsf_deriv * (r - rc))
    return float(u_lj), float(u_q), float(rc_com), False


def eval_deployed_2b_lut(
    r_com: Union[float, np.ndarray],
    lut_K: np.ndarray,
    r_min_A: float,
    r_max_A: float,
) -> np.ndarray:
    """Evaluate the 1D 2B COM residual lookup table matching ``cuda-mof-gcmc/src/proposer_dll.cu``."""
    r = np.asarray(r_com, dtype=np.float64)
    out = np.zeros_like(r, dtype=np.float64)
    lut_f32 = np.asarray(lut_K, dtype=np.float32)
    n_bins = int(lut_f32.size)
    rmin = float(r_min_A)
    rmax = float(r_max_A)
    if n_bins < 2 or rmax <= rmin:
        return out

    lut = lut_f32.astype(np.float64)
    inv_dr = float(n_bins - 1) / (rmax - rmin)
    active = r < rmax
    if not np.any(active):
        return out

    u_pos = (r[active] - rmin) * inv_dr
    vals = np.empty_like(u_pos, dtype=np.float64)

    low = u_pos <= 0.0
    if np.any(low):
        slope = min(0.0, float(lut[1] - lut[0]))
        vals[low] = lut[0] + slope * u_pos[low]

    mid = ~low
    if np.any(mid):
        u_m = u_pos[mid]
        idx0 = np.floor(u_m).astype(np.int64)
        high = idx0 >= (n_bins - 1)
        vals_m = np.empty_like(u_m, dtype=np.float64)
        if np.any(high):
            vals_m[high] = lut[n_bins - 1]
        in_range = ~high
        if np.any(in_range):
            i0 = idx0[in_range]
            frac = u_m[in_range] - i0.astype(np.float64)
            vals_m[in_range] = lut[i0] + frac * (lut[i0 + 1] - lut[i0])
        vals[mid] = vals_m

    out[active] = vals
    return out


def _solve_1b_model(
    X_rad: np.ndarray,
    X_phi: np.ndarray,
    y_K: np.ndarray,
    dmin: np.ndarray,
    env_counts: np.ndarray,
    n_chan: int,
    n_env: int,
    n_rad: int,
    active_q_modes: bool,
    ob_cfg: OneBodyConfig,
    seed: int,
    env_sigs: Optional[list] = None,
) -> Dict[str, Any]:
    from scipy.linalg import null_space
    from scipy.optimize import lsq_linear

    N = len(y_K)
    if N < 4:
        raise RuntimeError(f"Only {N} valid 1-body configurations survived energy filtering; cannot fit 1B model.")

    if active_q_modes and n_env >= 2:
        ns = null_space(env_counts.reshape(1, -1))
        X_ew = X_phi @ ns
        n_q_modes = ns.shape[1]
    else:
        ns = np.zeros((n_env, 0), dtype=np.float64)
        X_ew = np.zeros((N, 0), dtype=np.float64)
        n_q_modes = 0

    X_sr = X_rad.reshape(N, n_chan * n_env * n_rad)
    n_sr = X_sr.shape[1]
    X_full = np.hstack([X_sr, X_ew]) if n_q_modes > 0 else X_sr
    n_params = X_full.shape[1]

    is_metal_env = [
        (int(env_sigs[e][0]) not in _NONMETAL_1B_BOUNDS) if (env_sigs is not None and e < len(env_sigs)) else True
        for e in range(n_env)
    ]

    lb = np.full(n_params, -1200.0, dtype=np.float64)
    ub = np.full(n_params, +2000.0, dtype=np.float64)
    reg_diag = np.full(n_params, 6.0, dtype=np.float64)
    for c in range(n_chan):
        for e in range(n_env):
            base = (c * n_env + e) * n_rad
            lb[base] = float(ob_cfg.core_lb)
            ub[base] = float(ob_cfg.core_ub)
            reg_diag[base] = float(ob_cfg.core_reg)
            for k in range(1, n_rad):
                col = base + k
                if k <= 3:
                    lb[col] = -2500.0 if is_metal_env[e] else -1200.0
                    ub[col] = 6000.0
                    reg_diag[col] = 2.0
                elif k <= 5:
                    lb[col] = -2500.0 if is_metal_env[e] else -1200.0
                    ub[col] = 4000.0 if is_metal_env[e] else 2500.0
                    reg_diag[col] = 2.0
                else:
                    lb[col] = -1000.0
                    ub[col] = 1500.0
                    reg_diag[col] = 6.0
    for m in range(n_q_modes):
        lb[n_sr + m] = -float(ob_cfg.q_mode_bound)
        ub[n_sr + m] = +float(ob_cfg.q_mode_bound)
        reg_diag[n_sr + m] = float(ob_cfg.q_mode_reg)

    y_kJ = y_K * K_TO_KJMOL
    w_sample = np.where(
        y_kJ <= -10.0,
        2.5,
        np.where(
            y_kJ <= 15.0,
            np.where(dmin <= 2.80, 1.5, 1.0),
            1.0 / (1.0 + np.maximum(0.0, y_kJ - 15.0) / 15.0),
        ),
    )

    def _fit_subset(idx_sub: np.ndarray) -> np.ndarray:
        sw = np.sqrt(w_sample[idx_sub])[:, None]
        A_w = X_full[idx_sub] * sw
        b_w = y_K[idx_sub] * sw[:, 0]
        A_aug = np.vstack([A_w, np.diag(np.sqrt(reg_diag))])
        b_aug = np.concatenate([b_w, np.zeros(n_params, dtype=np.float64)])
        return lsq_linear(A_aug, b_aug, bounds=(lb, ub), method="trf", lsmr_tol="auto").x

    rng = np.random.default_rng(int(seed))
    perm = rng.permutation(N)
    n_val = min(N - 2, max(2, int(round(float(ob_cfg.val_fraction) * N))))
    if N >= 40:
        n_val = max(20, int(round(float(ob_cfg.val_fraction) * N)))
    val_idx = perm[:n_val]
    tr_idx = perm[n_val:]

    theta_cv = _fit_subset(tr_idx)
    pred_val = (X_full[val_idx] @ theta_cv) * K_TO_KJMOL
    true_val = y_kJ[val_idx]
    ss_res = float(np.sum((true_val - pred_val) ** 2))
    ss_tot = float(np.sum((true_val - np.mean(true_val)) ** 2))
    r2_val = 1.0 - (ss_res / max(1e-12, ss_tot))
    mae_val = float(np.mean(np.abs(true_val - pred_val)))
    rmse_val = float(math.sqrt(np.mean((true_val - pred_val) ** 2)))
    pocket_mask = (true_val <= -15.0) | (dmin[val_idx] <= 2.75)
    mae_pocket = float(np.mean(np.abs(true_val[pocket_mask] - pred_val[pocket_mask]))) if np.any(pocket_mask) else mae_val

    theta_all = _fit_subset(np.arange(N, dtype=np.int64))
    w_sr = theta_all[:n_sr].reshape(n_chan, n_env, n_rad)
    q_env = (ns @ theta_all[n_sr:]) if n_q_modes > 0 else np.zeros(n_env, dtype=np.float64)

    return {
        "w_sr": w_sr,
        "q_env": q_env,
        "r2_1b": float(r2_val),
        "mae_1b_kJ_mol": float(mae_val),
        "rmse_1b_kJ_mol": float(rmse_val),
        "mae_pocket_kJ_mol": float(mae_pocket),
        "n_val": int(n_val),
        "n_train": int(len(tr_idx)),
    }


def _identity_2b_result(r_min_A: float, r_max_A: float, n_lut: int) -> Dict[str, Any]:
    return {
        "gg_q_scale": 1.0,
        "gg_lj_scale": 1.0,
        "r_min_A": float(r_min_A),
        "r_max_A": float(r_max_A),
        "gg_com_lut_K": np.zeros(int(n_lut), dtype=np.float32),
        "r2_2b": None,
        "mae_2b_kJ_mol": None,
        "r2_2b_deployed_holdout": None,
        "mae_2b_deployed_holdout_kJ_mol": None,
        "mae_2b_classical_holdout_kJ_mol": None,
        "r2_2b_train": None,
        "mae_2b_train_kJ_mol": None,
        "n_2b_train": 0,
        "n_2b_val": 0,
        "mean_offset_classical_gg_kJ_mol": None,
        "mean_offset_distilled_2b_kJ_mol": None,
        "s_lj_at_bound": False,
        "s_q2_at_bound": False,
        "lut_clipped_bin_count": 0,
        "lut_clipped_bin_frac": 0.0,
        "cv_2b": None,
    }


def _solve_2b_model(
    u_lj0: np.ndarray,
    u_q0: np.ndarray,
    r_com: np.ndarray,
    u2_true_K: np.ndarray,
    r_cut_gg: float,
    tb_cfg: TwoBodyConfig,
    seed: int = 20260001,
) -> Dict[str, Any]:
    from scipy.optimize import lsq_linear

    u_lj0 = np.asarray(u_lj0, dtype=np.float64)
    u_q0 = np.asarray(u_q0, dtype=np.float64)
    r_com = np.asarray(r_com, dtype=np.float64)
    u2_true_K = np.asarray(u2_true_K, dtype=np.float64)
    M = int(len(u2_true_K))

    r_min_A = float(tb_cfg.lut_r_min_A)
    r_max_A = float(r_cut_gg)
    n_lut = int(tb_cfg.lut_bins)
    inner_zero = float(tb_cfg.lut_inner_zero_A)
    inner_taper = max(1e-6, float(tb_cfg.lut_inner_taper_A))
    lut_clip = float(tb_cfg.lut_clip_K)
    n_rbf = int(tb_cfg.n_rbf)

    if M < 16 or r_max_A <= r_min_A or float(np.max(np.abs(u2_true_K))) < 1e-6:
        return _identity_2b_result(r_min_A, r_max_A, n_lut)

    lut_r = np.linspace(r_min_A, r_max_A, n_lut, dtype=np.float64)
    mu_hi = max(3.60, r_max_A - 0.70)
    mu_lo = min(3.10, inner_zero + 0.35, mu_hi)
    mu_2b = np.linspace(mu_lo, mu_hi, n_rbf, dtype=np.float64)
    spacing_mu = float(mu_2b[1] - mu_2b[0]) if n_rbf >= 2 else 0.65
    sig_2b = max(0.45, 0.7 * spacing_mu)
    r_on = min(r_max_A - 0.25, max(3.60, r_max_A - 1.5))
    inv_span = 1.0 / max(1e-6, r_max_A - r_on)

    def _rad_basis(r_arr: np.ndarray) -> np.ndarray:
        t_in = np.clip((r_arr - inner_zero) / inner_taper, 0.0, 1.0)
        f_in = np.where(r_arr <= inner_zero, 0.0, 0.5 * (1.0 - np.cos(math.pi * t_in)))
        t_tap = np.clip((r_arr - r_on) * inv_span, 0.0, 1.0)
        f_cut = np.where(r_arr >= r_max_A, 0.0, 0.5 * (1.0 + np.cos(math.pi * t_tap)))
        diff = r_arr[:, None] - mu_2b[None, :]
        return np.exp(-(diff * diff) / (2.0 * sig_2b * sig_2b)) * (f_in * f_cut)[:, None]

    B_2b = _rad_basis(r_com)
    B_lut = _rad_basis(lut_r)
    X = np.column_stack([u_lj0, u_q0, B_2b])
    n_p = X.shape[1]

    lb = np.full(n_p, float(tb_cfg.rbf_weight_bounds[0]), dtype=np.float64)
    ub = np.full(n_p, float(tb_cfg.rbf_weight_bounds[1]), dtype=np.float64)
    lb[0], ub[0] = float(tb_cfg.s_lj_bounds[0]), float(tb_cfg.s_lj_bounds[1])
    lb[1], ub[1] = float(tb_cfg.s_q2_bounds[0]), float(tb_cfg.s_q2_bounds[1])

    prior = np.zeros(n_p, dtype=np.float64)
    prior[0] = float(np.clip(1.0, lb[0], ub[0]))
    prior[1] = float(np.clip(1.0, lb[1], ub[1]))
    reg_w = np.full(n_p, float(tb_cfg.reg_rbf), dtype=np.float64)
    reg_w[0] = float(tb_cfg.reg_scale)
    reg_w[1] = float(tb_cfg.reg_scale)

    y_kJ = u2_true_K * K_TO_KJMOL
    sw_all = np.sqrt(np.where(y_kJ <= 10.0, 1.0, 1.0 / (1.0 + np.maximum(0.0, y_kJ - 10.0) / 15.0)))

    def _fit_subset(idx_sub: np.ndarray) -> np.ndarray:
        sw = sw_all[idx_sub]
        A_w = X[idx_sub] * sw[:, None]
        b_w = u2_true_K[idx_sub] * sw
        A_aug = np.vstack([A_w, np.diag(np.sqrt(reg_w))])
        b_aug = np.concatenate([b_w, np.sqrt(reg_w) * prior])
        return lsq_linear(A_aug, b_aug, bounds=(lb, ub), method="trf", lsmr_tol="auto").x

    def _build_lut(w_rad: np.ndarray) -> Tuple[np.ndarray, int, float]:
        raw = (B_lut @ w_rad).astype(np.float64)
        raw[lut_r <= inner_zero] = 0.0
        raw[-1] = 0.0
        clipped_mask = np.abs(raw) > lut_clip if lut_clip > 0.0 else (np.abs(raw) > 0.0)
        n_clip = int(np.sum(clipped_mask))
        lut = np.clip(raw, -lut_clip, +lut_clip)
        return lut.astype(np.float32), n_clip, float(n_clip / max(1, n_lut))

    def _eval_deployed(idx_sub: np.ndarray, lj_sc: float, q_sc: float, lut_f32: np.ndarray) -> np.ndarray:
        return (
            float(lj_sc) * u_lj0[idx_sub]
            + (float(q_sc) ** 2) * u_q0[idx_sub]
            + eval_deployed_2b_lut(r_com[idx_sub], lut_f32, r_min_A, r_max_A)
        )

    all_idx = np.arange(M, dtype=np.int64)
    theta_all = _fit_subset(all_idx)
    gg_lj_scale = float(theta_all[0])
    s_q2 = float(theta_all[1])
    gg_q_scale = math.sqrt(max(0.0, s_q2))
    lut_K, n_clip, frac_clip = _build_lut(theta_all[2:])

    tol_b = 1.0e-4
    s_lj_at_bound = bool(abs(gg_lj_scale - lb[0]) <= tol_b or abs(gg_lj_scale - ub[0]) <= tol_b)
    s_q2_at_bound = bool(abs(s_q2 - lb[1]) <= tol_b or abs(s_q2 - ub[1]) <= tol_b)

    pred_all_K = _eval_deployed(all_idx, gg_lj_scale, gg_q_scale, lut_K)
    ss_res_all = float(np.sum((u2_true_K - pred_all_K) ** 2))
    ss_tot_all = float(np.sum((u2_true_K - np.mean(u2_true_K)) ** 2))
    r2_train = 1.0 - ss_res_all / max(1e-12, ss_tot_all)
    mae_train_kJ = float(np.mean(np.abs(u2_true_K - pred_all_K)) * K_TO_KJMOL)

    cv_summary: Optional[Dict[str, Any]] = None
    k_folds = int(tb_cfg.cv_folds)
    if k_folds >= 2 and M >= k_folds * 4:
        rng_cv = np.random.default_rng(int(seed) + 997)
        folds = np.array_split(rng_cv.permutation(M), k_folds)
        fold_records: List[Dict[str, Any]] = []
        for f_idx in range(k_folds):
            va = folds[f_idx]
            tr = np.concatenate([folds[j] for j in range(k_folds) if j != f_idx])
            th = _fit_subset(tr)
            lj_f = float(th[0])
            q_f = math.sqrt(max(0.0, float(th[1])))
            lut_f, n_clip_f, frac_clip_f = _build_lut(th[2:])
            pr = _eval_deployed(va, lj_f, q_f, lut_f)
            tr_y = u2_true_K[va]
            cl_y = u_lj0[va] + u_q0[va]
            diff = (tr_y - pr) * K_TO_KJMOL
            diff_cl = (tr_y - cl_y) * K_TO_KJMOL
            ssr = float(np.sum((tr_y - pr) ** 2))
            sst = float(np.sum((tr_y - np.mean(tr_y)) ** 2))
            fold_records.append({
                "fold": f_idx,
                "n_train": int(len(tr)),
                "n_val": int(len(va)),
                "gg_lj_scale": lj_f,
                "gg_q_scale": q_f,
                "mae_kJ_mol": float(np.mean(np.abs(diff))),
                "rmse_kJ_mol": float(math.sqrt(np.mean(diff * diff))),
                "r2": float(1.0 - ssr / max(1e-12, sst)),
                "classical_mae_kJ_mol": float(np.mean(np.abs(diff_cl))),
                "clipped_bin_count": n_clip_f,
                "clipped_bin_frac": frac_clip_f,
            })
        maes = np.array([r["mae_kJ_mol"] for r in fold_records], dtype=np.float64)
        rmses = np.array([r["rmse_kJ_mol"] for r in fold_records], dtype=np.float64)
        r2s = np.array([r["r2"] for r in fold_records], dtype=np.float64)
        cmaes = np.array([r["classical_mae_kJ_mol"] for r in fold_records], dtype=np.float64)
        cfracs = np.array([r["clipped_bin_frac"] for r in fold_records], dtype=np.float64)
        cv_summary = {
            "n_folds": k_folds,
            "n_samples": M,
            "mae_mean_kJ_mol": float(np.mean(maes)),
            "mae_std_kJ_mol": float(np.std(maes, ddof=1)),
            "rmse_mean_kJ_mol": float(np.mean(rmses)),
            "rmse_std_kJ_mol": float(np.std(rmses, ddof=1)),
            "r2_mean": float(np.mean(r2s)),
            "r2_std": float(np.std(r2s, ddof=1)),
            "classical_mae_mean_kJ_mol": float(np.mean(cmaes)),
            "classical_mae_std_kJ_mol": float(np.std(cmaes, ddof=1)),
            "clipped_bin_frac_mean": float(np.mean(cfracs)),
            "clipped_bin_frac_min": float(np.min(cfracs)),
            "clipped_bin_frac_max": float(np.max(cfracs)),
            "folds": fold_records,
        }

    base = {
        "gg_q_scale": float(gg_q_scale),
        "gg_lj_scale": float(gg_lj_scale),
        "r_min_A": float(r_min_A),
        "r_max_A": float(r_max_A),
        "gg_com_lut_K": lut_K,
        "r2_2b_train": float(r2_train),
        "mae_2b_train_kJ_mol": float(mae_train_kJ),
        "s_lj_at_bound": s_lj_at_bound,
        "s_q2_at_bound": s_q2_at_bound,
        "lut_clipped_bin_count": n_clip,
        "lut_clipped_bin_frac": frac_clip,
        "cv_2b": cv_summary,
    }

    if M >= 24:
        rng = np.random.default_rng(int(seed))
        perm = rng.permutation(M)
        n_val = max(16, int(round(float(tb_cfg.val_fraction) * M)))
        n_val = min(n_val, M - 4)
        val_idx = perm[:n_val]
        tr_idx = perm[n_val:]

        theta_cv = _fit_subset(tr_idx)
        lj_cv = float(theta_cv[0])
        q_cv = math.sqrt(max(0.0, float(theta_cv[1])))
        lut_K_cv, _, _ = _build_lut(theta_cv[2:])

        pred_val_K = _eval_deployed(val_idx, lj_cv, q_cv, lut_K_cv)
        true_val_K = u2_true_K[val_idx]
        pred_classical_val_K = u_lj0[val_idx] + u_q0[val_idx]

        ss_res_val = float(np.sum((true_val_K - pred_val_K) ** 2))
        ss_tot_val = float(np.sum((true_val_K - np.mean(true_val_K)) ** 2))
        r2_val = 1.0 - ss_res_val / max(1e-12, ss_tot_val)
        mae_val_kJ = float(np.mean(np.abs(true_val_K - pred_val_K)) * K_TO_KJMOL)
        mae_classical_val_kJ = float(np.mean(np.abs(true_val_K - pred_classical_val_K)) * K_TO_KJMOL)
        base.update({
            "r2_2b": float(r2_val),
            "mae_2b_kJ_mol": float(mae_val_kJ),
            "r2_2b_deployed_holdout": float(r2_val),
            "mae_2b_deployed_holdout_kJ_mol": float(mae_val_kJ),
            "mae_2b_classical_holdout_kJ_mol": float(mae_classical_val_kJ),
            "n_2b_train": int(len(tr_idx)),
            "n_2b_val": int(n_val),
            "mean_offset_classical_gg_kJ_mol": float(np.mean(true_val_K - pred_classical_val_K) * K_TO_KJMOL),
            "mean_offset_distilled_2b_kJ_mol": float(np.mean(true_val_K - pred_val_K) * K_TO_KJMOL),
        })
        return base

    base.update({
        "r2_2b": float(r2_train),
        "mae_2b_kJ_mol": float(mae_train_kJ),
        "r2_2b_deployed_holdout": None,
        "mae_2b_deployed_holdout_kJ_mol": None,
        "mae_2b_classical_holdout_kJ_mol": None,
        "n_2b_train": int(M),
        "n_2b_val": 0,
        "mean_offset_classical_gg_kJ_mol": float(np.mean(u2_true_K - (u_lj0 + u_q0)) * K_TO_KJMOL),
        "mean_offset_distilled_2b_kJ_mol": float(np.mean(u2_true_K - pred_all_K) * K_TO_KJMOL),
    })
    return base


def _render_unit_cell_grids(
    grid_dims: Tuple[int, int, int],
    env_info: Dict[str, Any],
    dist_guest: GuestSpec,
    fit_1b: Dict[str, Any],
    ob_cfg: OneBodyConfig,
    slice_pts: int = 500_000,
    device=None,
) -> np.ndarray:
    nx, ny, nz = (int(grid_dims[0]), int(grid_dims[1]), int(grid_dims[2]))
    H_u = env_info["H_unit"]
    w_sr = fit_1b["w_sr"]
    q_env = fit_1b["q_env"]

    chan_q_map: Dict[int, float] = {}
    for s in dist_guest.sites:
        if s.lj_type >= 0 and s.lj_type not in chan_q_map:
            chan_q_map[int(s.lj_type)] = float(s.q)
    n_chan = len(chan_q_map)
    chan_q = np.array([chan_q_map[c] for c in range(n_chan)], dtype=np.float64)

    sa = np.arange(nx, dtype=np.float64) / float(nx)
    sb = np.arange(ny, dtype=np.float64) / float(ny)
    sc = np.arange(nz, dtype=np.float64) / float(nz)
    kz, ky, kx = np.meshgrid(sc, sb, sa, indexing="ij")
    cart_pts = np.stack([kx.ravel(), ky.ravel(), kz.ravel()], axis=1) @ H_u

    total = nx * ny * nz
    grids_flat = np.empty((n_chan, total), dtype=np.float32)
    dummy_q = np.zeros(1, dtype=np.float64)
    w_sr_flat = [w_sr[c].ravel().astype(np.float64) for c in range(n_chan)]
    clip_lo, clip_hi = float(ob_cfg.grid_clip_K[0]), float(ob_cfg.grid_clip_K[1])

    for g0 in range(0, total, max(1024, int(slice_pts))):
        g1 = min(total, g0 + max(1024, int(slice_pts)))
        rad_pts, phi_pts, _ = _eval_unit_basis_torch(
            cart_pts[g0:g1],
            site_chan_idx=None,
            n_pts_per_mol=1,
            n_chan=1,
            guest_chan_q=dummy_q,
            env_info=env_info,
            ob_cfg=ob_cfg,
            device=device,
            chunk_pts=16384,
        )
        phi_term = phi_pts.astype(np.float64) @ q_env
        rad_2d = rad_pts.reshape(g1 - g0, -1).astype(np.float64)
        for c in range(n_chan):
            val = rad_2d @ w_sr_flat[c] + chan_q[c] * phi_term
            grids_flat[c, g0:g1] = np.clip(val, clip_lo, clip_hi).astype(np.float32)

    return np.ascontiguousarray(grids_flat.reshape(n_chan, nz, ny, nx), dtype=np.float32)


def resolve_model_sha256(target: Any, model_name: str = "", explicit_sha: Optional[str] = None) -> Optional[str]:
    if explicit_sha and str(explicit_sha).strip():
        return str(explicit_sha).strip()
    if model_name:
        try:
            if Path(str(model_name)).is_file():
                return sha256_file(str(model_name))
        except OSError:
            pass
    if target is None:
        return None
    for attr in ("model_file_path",):
        fp = getattr(target, attr, None)
        if fp:
            try:
                if Path(str(fp)).is_file():
                    return sha256_file(str(fp))
            except OSError:
                pass
    t_sha = getattr(target, "model_sha256", None)
    if isinstance(t_sha, str) and t_sha.strip():
        return t_sha.strip()
    mace_calc = getattr(target, "mace_calc", None)
    if mace_calc is not None:
        for attr in ("model_paths", "model_path"):
            raw_paths = getattr(mace_calc, attr, None)
            if not raw_paths:
                continue
            cand_list = list(raw_paths) if isinstance(raw_paths, (list, tuple)) else [raw_paths]
            digests = [d for p in cand_list if p and (d := sha256_file(str(p)))]
            if len(digests) == 1:
                return digests[0]
            if len(digests) > 1:
                return sha256_json_obj(digests)
    candidates = [getattr(target, a, None) for a in ("mace_model", "model")]
    if mace_calc is not None:
        mods = getattr(mace_calc, "models", None)
        candidates.extend(mods if isinstance(mods, (list, tuple)) else [mods])
    for mod in candidates:
        if mod is not None and callable(getattr(mod, "state_dict", None)):
            try:
                digest = hash_state_dict(mod.state_dict())
                if digest is not None:
                    return digest
            except Exception:
                continue
    return None


def compute_distill_cache_key(
    cfg: DistillConfig,
    structure_sha256: str,
    supercell: Tuple[int, int, int],
    dist_guest: GuestSpec,
    grid_dims: Tuple[int, int, int],
    model_name: str,
    model_sha256: Optional[str],
) -> str:
    """Compute a deterministic SHA-256 fingerprint covering structure, guest, model, and ALL hyperparameters."""
    real_geom = [
        {"symbol": s.symbol, "Z": int(s.Z), "pos": [round(float(v), 8) for v in s.pos]}
        for s in dist_guest.real_sites()
    ]
    sites_all = [
        {
            "symbol": s.symbol,
            "Z": int(s.Z),
            "pos": [round(float(v), 8) for v in s.pos],
            "q": round(float(s.q), 8),
            "eps": round(float(s.eps_K), 8),
            "sig": round(float(s.sigma_A), 8),
        }
        for s in dist_guest.sites
    ]
    payload = {
        "schema": SCHEMA_NAME,
        "version": DISTILL_VERSION,
        "structure_sha256": str(structure_sha256),
        "supercell": [int(x) for x in supercell],
        "guest_real_geom_sha256": sha256_json_obj(real_geom),
        "guest_sites_sha256": sha256_json_obj(sites_all),
        "grid_dims": [int(x) for x in grid_dims],
        "model": str(model_name),
        "model_sha256": model_sha256,
        "dispersion": bool(cfg.target.dispersion) if cfg.target.backend == "mace" else False,
        "dispersion_xc": str(cfg.target.dispersion_xc) if (cfg.target.backend == "mace" and cfg.target.dispersion) else "",
        "dtype": str(cfg.target.dtype),
        "only_1b": not bool(cfg.two_body.enabled),
        "params": cfg.to_cache_payload(),
    }
    return sha256_json_obj(payload)


def _structure_digest(cif_path: Optional[Union[str, Path]], uc_atoms: Any) -> str:
    if cif_path:
        d = sha256_file(cif_path)
        if d is not None:
            return d
    payload = {
        "cell": np.round(np.asarray(uc_atoms.get_cell(), dtype=np.float64), 10).tolist(),
        "Z": [int(z) for z in uc_atoms.get_atomic_numbers()],
        "frac": np.round(np.mod(np.asarray(uc_atoms.get_scaled_positions(), dtype=np.float64), 1.0), 10).tolist(),
    }
    return f"atoms:{sha256_json_obj(payload)}"


def _channel_map_metadata(dist_guest: GuestSpec) -> List[Dict[str, Any]]:
    by_ch: Dict[int, Dict[str, Any]] = {}
    for idx, s in enumerate(dist_guest.sites):
        if s.lj_type < 0:
            continue
        ch = int(s.lj_type)
        if ch not in by_ch:
            by_ch[ch] = {
                "channel": ch,
                "symbol": s.symbol,
                "Z": int(s.Z),
                "q": float(s.q),
                "site_indices": [],
            }
        by_ch[ch]["site_indices"].append(idx)
    return [by_ch[c] for c in sorted(by_ch.keys())]


def load_distill_cache(cache_npz_path: Union[str, Path]) -> Dict[str, Any]:
    """Load a distilled ``.npz`` + ``.json`` cache pair."""
    p_npz = Path(cache_npz_path)
    p_json = p_npz.with_suffix(".json")
    if not p_npz.is_file():
        raise FileNotFoundError(f"Cache NPZ not found: {p_npz}")
    if not p_json.is_file():
        raise FileNotFoundError(f"Cache JSON sidecar not found: {p_json}")
    with np.load(p_npz, allow_pickle=False) as data:
        grids_u_lj = np.ascontiguousarray(data["grids_u_lj"], dtype=np.float32)
        gg_com_lut_K = np.ascontiguousarray(data["gg_com_lut_K"], dtype=np.float32)
    meta = json.loads(p_json.read_text(encoding="utf-8"))
    return {
        "cache_hit": True,
        "cache_npz_path": str(p_npz),
        "cache_json_path": str(p_json),
        "distill_sha256": meta["distill_sha256"],
        "grids_u_lj": grids_u_lj,
        "gg_com_lut_K": gg_com_lut_K,
        "gg_q_scale": float(meta["gg_q_scale"]),
        "gg_lj_scale": float(meta["gg_lj_scale"]),
        "gg_lut_rmin_A": float(meta["gg_lut_rmin_A"]),
        "gg_lut_rmax_A": float(meta["gg_lut_rmax_A"]),
        "summary": meta,
    }


def _emit_warning(msg: str, bucket: List[str]) -> None:
    bucket.append(msg)
    warnings.warn(msg, UserWarning, stacklevel=3)


def distill_from_config(
    cfg: DistillConfig,
    target: Optional[BatchTarget] = None,
    uc_atoms: Any = None,
    guest: Optional[GuestSpec] = None,
) -> Dict[str, Any]:
    """Run (or fetch from cache) 1B+2B MLIP distillation specified by a :class:`DistillConfig`."""
    cfg.validate()
    t0 = time.perf_counter()
    emitted_warnings: List[str] = []

    cif_path = cfg.framework.cif_path
    charges: Optional[np.ndarray] = None
    if uc_atoms is None:
        if not cif_path:
            raise ValueError("framework.cif_path must be specified when uc_atoms is not passed.")
        uc, charges, cif_warns = load_framework_cif(
            cif_path, use_charges=cfg.framework.use_cif_charges_for_sampling
        )
        for w in cif_warns:
            _emit_warning(w, emitted_warnings)
    else:
        uc = uc_atoms.copy()
        uc.set_pbc(True)
        if cfg.framework.use_cif_charges_for_sampling and "initial_charges" in uc.arrays:
            q_raw = np.asarray(uc.arrays["initial_charges"], dtype=np.float64)
            if q_raw.shape == (len(uc),) and np.all(np.isfinite(q_raw)) and np.any(np.abs(q_raw) > 0.0):
                charges = q_raw.copy()

    raw_guest = guest if guest is not None else load_guest(
        name=cfg.guest.preset, guest_file=cfg.guest.file, inline=cfg.guest.inline
    )
    dist_guest = make_distilled_guest_spec(raw_guest)
    real_sites = dist_guest.real_sites()
    n_real = len(real_sites)
    local_real = dist_guest.real_local_positions()
    site_chan_idx = np.array([s.lj_type for s in real_sites], dtype=np.int32)
    chan_meta = _channel_map_metadata(dist_guest)
    n_chan = len(chan_meta)
    guest_chan_q = np.array([c["q"] for c in chan_meta], dtype=np.float64)

    H_unit = np.asarray(uc.get_cell(), dtype=np.float64)
    supercell = resolve_supercell(
        H_unit,
        cfg.framework.supercell,
        auto_min_r_cut_gg_A=cfg.framework.auto_min_r_cut_gg_A,
        min_image_fraction=cfg.two_body.min_image_fraction,
    )
    fw_super = uc.repeat(supercell)
    H_super = np.asarray(fw_super.get_cell(), dtype=np.float64)
    inv_H_super = np.linalg.inv(H_super)
    perp_super = cell_perp_widths(H_super, inv_H_super)
    min_perp_super = float(np.min(perp_super))
    r_cut_gg = min(float(cfg.two_body.r_cut_max_A), float(cfg.two_body.min_image_fraction) * min_perp_super)

    only_1b = not bool(cfg.two_body.enabled)
    if not only_1b:
        min_feasible = float(cfg.two_body.min_com_dist_A) + 0.15
        rec_sc = recommend_min_supercell(
            H_unit, cfg.two_body.min_recommended_r_cut_A, cfg.two_body.min_image_fraction
        )
        if r_cut_gg <= min_feasible:
            raise ValueError(
                f"Supercell {list(supercell)} gives min perpendicular width {min_perp_super:.2f} A and "
                f"r_cut_gg={r_cut_gg:.2f} A <= {min_feasible:.2f} A, too small for 2B dimer sampling. "
                f"Use supercell={list(rec_sc)} (or framework.supercell='auto')."
            )
        if r_cut_gg < float(cfg.two_body.min_recommended_r_cut_A):
            msg = (
                f"Supercell {list(supercell)} yields small r_cut_gg={r_cut_gg:.2f} A "
                f"(min_perp_width={min_perp_super:.2f} A < {cfg.two_body.min_recommended_r_cut_A / cfg.two_body.min_image_fraction:.2f} A). "
                f"Recommended minimum supercell for r_cut_gg >= {cfg.two_body.min_recommended_r_cut_A:.1f} A: "
                f"{list(rec_sc)} (or set framework.supercell: auto)."
            )
            if cfg.two_body.strict_supercell:
                raise ValueError(msg)
            _emit_warning(msg, emitted_warnings)

    grid_dims, actual_spacings, grid_ram_mb = compute_grid_dims(H_unit, cfg.grid, n_chan)
    if max(actual_spacings) > float(cfg.grid.warn_spacing_A):
        _emit_warning(
            f"Actual 1B grid spacing {[round(s, 4) for s in actual_spacings]} A exceeds "
            f"{cfg.grid.warn_spacing_A:.3f} A (grid_dims={list(grid_dims)}, max_grid_dim={cfg.grid.max_grid_dim}, "
            f"estimated float32 RAM={grid_ram_mb:.1f} MB). Consider raising grid.max_grid_dim or setting grid.dims.",
            emitted_warnings,
        )

    model_name = cfg.target.model or getattr(target, "model_name", "") or cfg.target.ase_factory or "custom"
    resolved_model_sha = resolve_model_sha256(target, model_name=model_name, explicit_sha=cfg.target.model_sha256)
    struct_sha = _structure_digest(cif_path, uc)
    cache_key = compute_distill_cache_key(
        cfg=cfg,
        structure_sha256=struct_sha,
        supercell=supercell,
        dist_guest=dist_guest,
        grid_dims=grid_dims,
        model_name=model_name,
        model_sha256=resolved_model_sha,
    )

    cdir = Path(cfg.output.cache_dir)
    cdir.mkdir(parents=True, exist_ok=True)
    p_npz = cdir / f"distill_{cache_key[:16]}.npz"
    p_json = p_npz.with_suffix(".json")
    if not cfg.output.force_recompute and p_npz.is_file() and p_json.is_file():
        meta_chk = json.loads(p_json.read_text(encoding="utf-8"))
        cached_msha = meta_chk.get("model_sha256")
        model_sha_ok = resolved_model_sha is None or cached_msha is None or cached_msha == resolved_model_sha
        if (
            meta_chk.get("distill_sha256") == cache_key
            and list(meta_chk.get("grid_dims", [])) == list(grid_dims)
            and bool(meta_chk.get("only_1b", False)) == bool(only_1b)
            and model_sha_ok
        ):
            out = load_distill_cache(p_npz)
            out["distill_wall_s"] = float(time.perf_counter() - t0)
            if cfg.output.verbose:
                r2_2b_v = meta_chk.get("r2_2b")
                r2_2b_str = "skipped(only_1b)" if only_1b else ("N/A" if r2_2b_v is None else f"{float(r2_2b_v):.4f}")
                print(f"[mof-distill CACHE HIT] {p_npz} (R2_1b={meta_chk['r2_1b']:.4f}, R2_2b={r2_2b_str})")
            _run_optional_exports(out, cfg)
            return out

    if target is None:
        target = build_target_from_config(cfg, uc_atoms=uc, supercell=supercell, guest=dist_guest)
        if resolved_model_sha is None:
            resolved_model_sha = resolve_model_sha256(target, model_name=model_name, explicit_sha=cfg.target.model_sha256)
            if resolved_model_sha is not None:
                cache_key = compute_distill_cache_key(
                    cfg=cfg,
                    structure_sha256=struct_sha,
                    supercell=supercell,
                    dist_guest=dist_guest,
                    grid_dims=grid_dims,
                    model_name=model_name,
                    model_sha256=resolved_model_sha,
                )
                p_npz = cdir / f"distill_{cache_key[:16]}.npz"
                p_json = p_npz.with_suffix(".json")
                if not cfg.output.force_recompute and p_npz.is_file() and p_json.is_file():
                    meta_chk = json.loads(p_json.read_text(encoding="utf-8"))
                    if meta_chk.get("distill_sha256") == cache_key:
                        out = load_distill_cache(p_npz)
                        out["distill_wall_s"] = float(time.perf_counter() - t0)
                        _run_optional_exports(out, cfg)
                        return out

    rng = np.random.default_rng(int(cfg.seed))
    env_info = assign_framework_environments(uc, charges=charges)
    n_env = len(env_info["unique_sigs"])
    active_q_modes = (n_env >= 2) and (float(np.max(np.abs(guest_chan_q))) > 1e-8)

    fw_super_frac = np.mod(np.asarray(fw_super.get_scaled_positions(), dtype=np.float64), 1.0)
    fw_super_pos = fw_super_frac @ H_super
    active_super = fw_super_pos[np.tile(env_info["active_mask"], int(np.prod(supercell)))]

    torch_dev = getattr(target, "device", None)
    if torch_dev is None:
        torch_dev = resolve_torch_device(cfg.target.device)

    ob_cfg = cfg.one_body
    tb_cfg = cfg.two_body
    hc_rule = HardCoreRule.from_dict(cfg.hard_core.to_rule_dict())

    # 1. Stratified single-molecule candidate sampling using exact multi-image MIC up to shell boundary
    n_1b = int(ob_cfg.n_samples)
    n_pool = max(n_1b * int(ob_cfg.pool_multiplier), int(ob_cfg.min_pool))
    n_near = int(round(float(ob_cfg.near_anchor_fraction) * n_pool))
    anchor_idx = rng.integers(0, len(active_super), size=n_near)
    u_dir = rng.normal(size=(n_near, 3))
    u_dir /= np.maximum(1e-12, np.linalg.norm(u_dir, axis=1, keepdims=True))
    radii = rng.uniform(float(ob_cfg.near_radius_bounds_A[0]), float(ob_cfg.near_radius_bounds_A[1]), size=(n_near, 1))
    c_near = ((active_super[anchor_idx] + radii * u_dir) @ inv_H_super % 1.0) @ H_super
    c_uni = rng.random((n_pool - n_near, 3)) @ H_super
    c_pool = np.vstack([c_near, c_uni])
    q_pool = (
        np.tile(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float64), (n_pool, 1))
        if dist_guest.is_isotropic
        else _rand_uniform_quats(rng, n_pool)
    )

    offs_pool = quat_rotate_batch(q_pool, local_real)
    pts_pool = (c_pool[:, None, :] + offs_pool).reshape(-1, 3)
    has_h = any(int(s.Z) == 1 for s in real_sites)
    d_clash = float(ob_cfg.d_clash_h_A if has_h else ob_cfg.d_clash_heavy_A)
    r_shell1, r_shell2 = float(ob_cfg.shell_bounds_A[0]), float(ob_cfg.shell_bounds_A[1])
    # Exact for every periodic distance <= max(r_shell2, d_clash), guaranteeing exact clash & shell assignment.
    r_exact_screen = max(r_shell2, d_clash)
    dmin_pts = min_periodic_distances_exact(pts_pool, fw_super_frac, H_super, inv_H_super, r_cut=r_exact_screen)
    dmin_mol = np.min(dmin_pts.reshape(n_pool, n_real), axis=1)

    legal = np.where((dmin_mol >= d_clash) & (dmin_mol <= float(ob_cfg.d_max_A)))[0]
    if len(legal) < 4:
        raise RuntimeError(
            f"Only {len(legal)} clash-free 1B candidate poses found out of {n_pool} "
            f"(d_clash={d_clash:.2f} A). Check framework geometry/unit cell or adjust one_body.d_clash_*."
        )
    d_leg = dmin_mol[legal]
    b1 = legal[(d_leg >= d_clash) & (d_leg <= r_shell1)]
    b2 = legal[(d_leg > r_shell1) & (d_leg <= r_shell2)]
    b3 = legal[d_leg > r_shell2]
    q1 = int(round(float(ob_cfg.shell_fractions[0]) * n_1b))
    q2 = int(round(float(ob_cfg.shell_fractions[1]) * n_1b))
    q3 = n_1b - q1 - q2

    chosen = []
    for arr, quota in ((b1, q1), (b2, q2), (b3, q3)):
        if len(arr) > 0 and quota > 0:
            chosen.append(rng.choice(arr, size=min(quota, len(arr)), replace=False))
    sel_1b = np.concatenate(chosen) if chosen else np.zeros(0, dtype=np.int64)
    if len(sel_1b) < n_1b:
        rem = np.setdiff1d(legal, sel_1b, assume_unique=False)
        need = min(len(rem), n_1b - len(sel_1b))
        if need > 0:
            sel_1b = np.concatenate([sel_1b, rng.choice(rem, size=need, replace=False)])

    states_1b = [
        {
            "N": 1,
            "cx": np.array([float(c_pool[i, 0])]),
            "cy": np.array([float(c_pool[i, 1])]),
            "cz": np.array([float(c_pool[i, 2])]),
            "qw": np.array([float(q_pool[i, 0])]),
            "qx": np.array([float(q_pool[i, 1])]),
            "qy": np.array([float(q_pool[i, 2])]),
            "qz": np.array([float(q_pool[i, 3])]),
        }
        for i in sel_1b
    ]
    t_eval1_0 = time.perf_counter()
    ev_1b = target.eval_batch(states_1b)
    t_mace1_s = float(time.perf_counter() - t_eval1_0)

    y_1b_all = np.array([float(e[0]) for e in ev_1b], dtype=np.float64)
    ov_1b_all = np.array([bool(e[1]) for e in ev_1b], dtype=bool)
    keep_1b = (~ov_1b_all) & np.isfinite(y_1b_all) & (y_1b_all <= float(ob_cfg.max_energy_K))
    sel_kept = sel_1b[keep_1b]
    states_1b_kept = [st for st, ok in zip(states_1b, keep_1b) if ok]
    y_1b = y_1b_all[keep_1b]
    pts_1b = (c_pool[sel_kept][:, None, :] + offs_pool[sel_kept]).reshape(-1, 3)

    n_rad = 1 + len(ob_cfg.mu_centers_A)
    X_rad, X_phi, mol_dmin = _eval_unit_basis_torch(
        pts_1b,
        site_chan_idx=site_chan_idx,
        n_pts_per_mol=n_real,
        n_chan=n_chan,
        guest_chan_q=guest_chan_q,
        env_info=env_info,
        ob_cfg=ob_cfg,
        device=torch_dev,
    )
    fit_1b = _solve_1b_model(
        X_rad,
        X_phi,
        y_1b,
        mol_dmin,
        env_info["env_counts"],
        n_chan=n_chan,
        n_env=n_env,
        n_rad=n_rad,
        active_q_modes=active_q_modes,
        ob_cfg=ob_cfg,
        seed=int(cfg.seed) + 11,
        env_sigs=env_info["unique_sigs"],
    )

    # 2. Pore-confined 2-body dimer sampling (reusing evaluated 1B poses + lattice translations)
    if only_1b or int(tb_cfg.n_samples) == 0:
        dimer_pairs: List[Dict[str, Any]] = []
        t_mace2_s = 0.0
        fit_2b = _identity_2b_result(tb_cfg.lut_r_min_A, r_cut_gg, tb_cfg.lut_bins)
    else:
        low_idx = np.where(y_1b <= (float(tb_cfg.max_monomer_energy_kJ_mol) / K_TO_KJMOL))[0]
        if len(low_idx) < 20:
            low_idx = np.argsort(y_1b)[: min(80, len(y_1b))]

        sc_shifts = np.asarray(
            [
                np.array([ia, ib, ic], dtype=np.float64) @ H_unit
                for ia in range(supercell[0])
                for ib in range(supercell[1])
                for ic in range(supercell[2])
            ],
            dtype=np.float64,
        )

        dimer_pairs = []
        u_lj0_list: List[float] = []
        u_q0_list: List[float] = []
        rcom_list: List[float] = []
        e1_sum_list: List[float] = []
        n_2b = int(tb_cfg.n_samples)
        max_attempts = max(n_2b * int(tb_cfg.max_attempts_multiplier), int(tb_cfg.min_attempts))
        gg_screen_rule = HardCoreRule(
            fw_h_A=0.0,
            fw_heavy_A=0.0,
            gg_A=float(tb_cfg.min_atom_dist_A),
            virtual_sites_excluded=True,
        )
        for _ in range(max_attempts):
            if len(dimer_pairs) >= n_2b:
                break
            ia = int(rng.choice(low_idx))
            ib = int(rng.choice(low_idx))
            st_a = states_1b_kept[ia]
            st_b0 = states_1b_kept[ib]
            sh_b = sc_shifts[int(rng.integers(0, len(sc_shifts)))]
            ca = np.array([st_a["cx"][0], st_a["cy"][0], st_a["cz"][0]], dtype=np.float64)
            cb = np.array([st_b0["cx"][0] + sh_b[0], st_b0["cy"][0] + sh_b[1], st_b0["cz"][0] + sh_b[2]], dtype=np.float64)
            cb = ((cb @ inv_H_super) % 1.0) @ H_super
            qa = np.array([[st_a["qw"][0], st_a["qx"][0], st_a["qy"][0], st_a["qz"][0]]], dtype=np.float64)
            qb = np.array([[st_b0["qw"][0], st_b0["qx"][0], st_b0["qy"][0], st_b0["qz"][0]]], dtype=np.float64)
            ulj0, uq0, rc_com, ov = unscaled_gg_pair_energy_K(
                ca,
                qa,
                cb,
                qb,
                H_super,
                inv_H_super,
                dist_guest,
                r_cut_gg=r_cut_gg,
                dsf_alpha=float(tb_cfg.dsf_alpha),
                hard_core=hc_rule,
                perp_super=perp_super,
            )
            if ov or rc_com < float(tb_cfg.min_com_dist_A) or rc_com >= r_cut_gg - 0.1:
                continue
            oa_real = local_real if dist_guest.is_isotropic else quat_rotate_batch(qa, local_real)[0]
            ob_real = local_real if dist_guest.is_isotropic else quat_rotate_batch(qb, local_real)[0]
            if check_pair_gg_hard_core(
                ca[None, :] + oa_real,
                cb[None, :] + ob_real,
                dist_guest.real_atomic_numbers(),
                H_super,
                inv_H_super,
                gg_screen_rule,
                perp_super=perp_super,
            ):
                continue
            dimer_pairs.append({
                "N": 2,
                "cx": np.array([ca[0], cb[0]], dtype=np.float64),
                "cy": np.array([ca[1], cb[1]], dtype=np.float64),
                "cz": np.array([ca[2], cb[2]], dtype=np.float64),
                "qw": np.array([qa[0, 0], qb[0, 0]], dtype=np.float64),
                "qx": np.array([qa[0, 1], qb[0, 1]], dtype=np.float64),
                "qy": np.array([qa[0, 2], qb[0, 2]], dtype=np.float64),
                "qz": np.array([qa[0, 3], qb[0, 3]], dtype=np.float64),
            })
            u_lj0_list.append(ulj0)
            u_q0_list.append(uq0)
            rcom_list.append(rc_com)
            e1_sum_list.append(float(y_1b[ia] + y_1b[ib]))

        t_eval2_0 = time.perf_counter()
        ev_2b = target.eval_batch(dimer_pairs) if dimer_pairs else []
        t_mace2_s = float(time.perf_counter() - t_eval2_0)

        if dimer_pairs:
            u2_true = np.array([float(ev[0]) - e1s for ev, e1s in zip(ev_2b, e1_sum_list)], dtype=np.float64)
            ov_2b = np.array([bool(ev[1]) for ev in ev_2b], dtype=bool)
            valid_2b = (~ov_2b) & np.isfinite(u2_true) & (u2_true < float(tb_cfg.max_energy_K))
            fit_2b = _solve_2b_model(
                np.asarray(u_lj0_list, dtype=np.float64)[valid_2b],
                np.asarray(u_q0_list, dtype=np.float64)[valid_2b],
                np.asarray(rcom_list, dtype=np.float64)[valid_2b],
                u2_true[valid_2b],
                r_cut_gg=r_cut_gg,
                tb_cfg=tb_cfg,
                seed=int(cfg.seed) + 23,
            )
        else:
            _emit_warning(
                f"No valid 2B dimer poses sampled in {max_attempts} attempts; falling back to identity 2B baseline.",
                emitted_warnings,
            )
            fit_2b = _identity_2b_result(tb_cfg.lut_r_min_A, r_cut_gg, tb_cfg.lut_bins)

        if fit_2b["s_lj_at_bound"] or fit_2b["s_q2_at_bound"]:
            _emit_warning(
                f"2B scaling parameter reached its regression bound "
                f"(gg_lj_scale={fit_2b['gg_lj_scale']:.4f} in {list(tb_cfg.s_lj_bounds)}, "
                f"gg_q_scale^2={fit_2b['gg_q_scale'] ** 2:.4f} in {list(tb_cfg.s_q2_bounds)}). "
                f"Inspect two_body.s_lj_bounds / s_q2_bounds if wider relaxation is desired.",
                emitted_warnings,
            )
        if fit_2b["lut_clipped_bin_frac"] > 0.05:
            _emit_warning(
                f"{fit_2b['lut_clipped_bin_count']}/{tb_cfg.lut_bins} "
                f"({100.0 * fit_2b['lut_clipped_bin_frac']:.1f}%) 2B LUT bins were clipped at "
                f"+/-{tb_cfg.lut_clip_K:.1f} K. Consider increasing two_body.lut_clip_K if validated with cv_folds.",
                emitted_warnings,
            )

    # 3. Render 3D periodic unit-cell grid
    t_grid0 = time.perf_counter()
    grids_u_lj = _render_unit_cell_grids(
        grid_dims=grid_dims,
        env_info=env_info,
        dist_guest=dist_guest,
        fit_1b=fit_1b,
        ob_cfg=ob_cfg,
        slice_pts=cfg.grid.slice_pts,
        device=torch_dev,
    )
    t_grid_s = float(time.perf_counter() - t_grid0)
    total_wall_s = float(time.perf_counter() - t0)
    lut_arr = np.ascontiguousarray(fit_2b["gg_com_lut_K"], dtype=np.float32)

    meta: Dict[str, Any] = {
        # Portable self-contained schema header
        "schema": SCHEMA_NAME,
        "units": {"energy": "K", "length": "Angstrom", "charge": "e", "K_TO_KJMOL": K_TO_KJMOL},
        "grid_axis_order": ["channel", "z", "y", "x"],
        # cuda-mof-gcmc v1.4-compatible fields
        "version": DISTILL_VERSION,
        "hard_core_rule": cfg.hard_core.to_rule_dict(),
        "distill_sha256": cache_key,
        "only_1b": bool(only_1b),
        "cif_path": str(cif_path),
        "structure_sha256": struct_sha,
        "supercell": [int(x) for x in supercell],
        "guest_name": dist_guest.name,
        "model": str(model_name),
        "model_sha256": resolved_model_sha,
        "dispersion": bool(cfg.target.dispersion) if cfg.target.backend == "mace" else False,
        "dispersion_xc": str(cfg.target.dispersion_xc) if (cfg.target.backend == "mace" and cfg.target.dispersion) else "",
        "dtype": str(cfg.target.dtype),
        "grid_dims": [int(x) for x in grid_dims],
        "n_chan": int(n_chan),
        "n_fw_envs": int(n_env),
        "fw_env_sigs": [[s[0], list(s[1])] for s in env_info["unique_sigs"]],
        "q_env_eff": [float(q) for q in fit_1b["q_env"]],
        "n_1b_evaluated": int(len(sel_1b)),
        "n_1b_kept": int(len(y_1b)),
        "n_2b_evaluated": int(len(dimer_pairs)),
        "n_2b_train": int(fit_2b["n_2b_train"]),
        "n_2b_val": int(fit_2b["n_2b_val"]),
        "r2_1b": fit_1b["r2_1b"],
        "mae_1b_kJ_mol": fit_1b["mae_1b_kJ_mol"],
        "rmse_1b_kJ_mol": fit_1b["rmse_1b_kJ_mol"],
        "mae_pocket_kJ_mol": fit_1b["mae_pocket_kJ_mol"],
        "r2_2b": fit_2b["r2_2b"],
        "mae_2b_kJ_mol": fit_2b["mae_2b_kJ_mol"],
        "r2_2b_deployed_holdout": fit_2b["r2_2b_deployed_holdout"],
        "mae_2b_deployed_holdout_kJ_mol": fit_2b["mae_2b_deployed_holdout_kJ_mol"],
        "mae_2b_classical_holdout_kJ_mol": fit_2b["mae_2b_classical_holdout_kJ_mol"],
        "r2_2b_train": fit_2b["r2_2b_train"],
        "mae_2b_train_kJ_mol": fit_2b["mae_2b_train_kJ_mol"],
        "mean_offset_classical_gg_kJ_mol": fit_2b["mean_offset_classical_gg_kJ_mol"],
        "mean_offset_distilled_2b_kJ_mol": fit_2b["mean_offset_distilled_2b_kJ_mol"],
        "gg_q_scale": fit_2b["gg_q_scale"],
        "gg_lj_scale": fit_2b["gg_lj_scale"],
        "gg_lut_rmin_A": fit_2b["r_min_A"],
        "gg_lut_rmax_A": fit_2b["r_max_A"],
        "r_cut_gg_A": float(r_cut_gg),
        "dsf_alpha": float(tb_cfg.dsf_alpha),
        "t_mace1_s": t_mace1_s,
        "t_mace2_s": t_mace2_s,
        "t_grid_render_s": t_grid_s,
        "distill_wall_s": total_wall_s,
        # Self-contained geometry and guest metadata so .npz+.json work without the original CIF
        "unit_cell_H_A": H_unit.tolist(),
        "supercell_H_A": H_super.tolist(),
        "framework_unit_atoms": {
            "Z": [int(z) for z in env_info["Z"].tolist()],
            "frac": env_info["frac"].tolist(),
        },
        "guest_spec": dist_guest.to_dict(),
        "channel_map": chan_meta,
        "cv_2b": fit_2b["cv_2b"],
        "diagnostics": {
            "min_perp_width_super_A": min_perp_super,
            "r_cut_gg_A": float(r_cut_gg),
            "actual_grid_spacing_A": actual_spacings,
            "grid_ram_MB": grid_ram_mb,
            "s_lj_at_bound": bool(fit_2b["s_lj_at_bound"]),
            "s_q2_at_bound": bool(fit_2b["s_q2_at_bound"]),
            "lut_clipped_bin_count": int(fit_2b["lut_clipped_bin_count"]),
            "lut_clipped_bin_frac": float(fit_2b["lut_clipped_bin_frac"]),
            "warnings": emitted_warnings,
        },
        "arrays_sha256": {
            "grids_u_lj": sha256_bytes(grids_u_lj.tobytes()),
            "gg_com_lut_K": sha256_bytes(lut_arr.tobytes()),
        },
        "config": cfg.to_dict(),
    }

    tmp_npz = p_npz.with_suffix(".tmp.npz")
    with tmp_npz.open("wb") as f:
        np.savez(f, grids_u_lj=grids_u_lj, gg_com_lut_K=lut_arr)
    os.replace(tmp_npz, p_npz)

    tmp_json = p_json.with_suffix(".tmp.json")
    tmp_json.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    os.replace(tmp_json, p_json)

    if cfg.output.verbose:
        if only_1b:
            msg_2b = "2B: skipped (only_1b)"
        elif meta["mae_2b_kJ_mol"] is not None:
            tag = f"val={meta['n_2b_val']}" if meta["n_2b_val"] > 0 else f"insample={meta['n_2b_train']}"
            msg_2b = (
                f"2B({tag}): q_scale={meta['gg_q_scale']:.3f}, lj_scale={meta['gg_lj_scale']:.3f}, "
                f"R2={meta['r2_2b']:.4f}, MAE={meta['mae_2b_kJ_mol']:.2f} kJ/mol"
            )
        else:
            msg_2b = f"2B: identity fallback (n_2b={meta['n_2b_evaluated']})"
        print(
            f"[mof-distill DONE in {total_wall_s:.2f}s] envs={n_env}, chans={n_chan}, grid={list(grid_dims)} | "
            f"1B: R2={meta['r2_1b']:.4f}, MAE={meta['mae_1b_kJ_mol']:.2f} "
            f"(pocket {meta['mae_pocket_kJ_mol']:.2f}) kJ/mol | {msg_2b} | saved {p_npz}"
        )

    result = {
        "cache_hit": False,
        "cache_npz_path": str(p_npz),
        "cache_json_path": str(p_json),
        "distill_sha256": cache_key,
        "grids_u_lj": grids_u_lj,
        "gg_com_lut_K": lut_arr,
        "gg_q_scale": float(fit_2b["gg_q_scale"]),
        "gg_lj_scale": float(fit_2b["gg_lj_scale"]),
        "gg_lut_rmin_A": float(fit_2b["r_min_A"]),
        "gg_lut_rmax_A": float(fit_2b["r_max_A"]),
        "distill_wall_s": total_wall_s,
        "summary": meta,
    }
    _run_optional_exports(result, cfg)
    return result


def _run_optional_exports(cache: Dict[str, Any], cfg: DistillConfig) -> None:
    if not cfg.output.export_2b_csv and not cfg.output.export_cube_dir:
        return
    from .export import export_1b_cube, export_2b_csv

    if cfg.output.export_2b_csv:
        export_2b_csv(cache, cfg.output.export_2b_csv)
    if cfg.output.export_cube_dir:
        out_dir = Path(cfg.output.export_cube_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        n_chan = int(cache["grids_u_lj"].shape[0])
        cmap = {c["channel"]: c["symbol"] for c in cache["summary"].get("channel_map", [])}
        for ch in range(n_chan):
            sym = cmap.get(ch, f"ch{ch}")
            export_1b_cube(cache, ch, out_dir / f"grid_ch{ch}_{sym}.cube", unit=cfg.output.export_cube_unit)


def distill(
    cif_path: Union[str, Path, None] = None,
    guest: Union[str, GuestSpec] = "co2",
    target: Optional[BatchTarget] = None,
    supercell: Union[str, Tuple[int, int, int]] = "auto",
    cache_dir: Union[str, Path] = "distill_cache",
    only_1b: bool = False,
    n_1b: int = 1200,
    n_2b: int = 192,
    grid_spacing_A: float = 0.11,
    grid_dims: Optional[Tuple[int, int, int]] = None,
    cv_folds: int = 0,
    seed: int = 20260001,
    config_yaml: Optional[Union[str, Path]] = None,
    uc_atoms: Any = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """High-level entry point for running 1B+2B distillation from Python."""
    if config_yaml is not None:
        cfg = load_config(config_yaml)
        return distill_from_config(cfg, target=target, uc_atoms=uc_atoms, guest=guest if isinstance(guest, GuestSpec) else None)

    cfg = DistillConfig(seed=int(seed))
    cfg.framework.cif_path = "" if cif_path is None else str(cif_path)
    cfg.framework.supercell = supercell if isinstance(supercell, str) else tuple(int(x) for x in supercell)  # type: ignore[assignment]
    if isinstance(guest, str):
        cfg.guest.preset = guest
        guest_obj = None
    else:
        cfg.guest.preset = guest.name
        guest_obj = guest
    cfg.one_body.n_samples = int(n_1b)
    cfg.two_body.enabled = not bool(only_1b)
    cfg.two_body.n_samples = int(n_2b)
    cfg.two_body.cv_folds = int(cv_folds)
    cfg.grid.spacing_A = float(grid_spacing_A)
    cfg.grid.dims = tuple(int(d) for d in grid_dims) if grid_dims is not None else None  # type: ignore[assignment]
    cfg.output.cache_dir = str(cache_dir)
    cfg.output.verbose = bool(verbose)
    if target is not None and not hasattr(target, "mace_model"):
        cfg.target.backend = "ase"
        cfg.target.model = getattr(target, "model_name", type(target).__name__)
    return distill_from_config(cfg, target=target, uc_atoms=uc_atoms, guest=guest_obj)


def derive_only_1b_cache(
    full_cache_npz_path: Union[str, Path],
    cache_dir: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Create a bit-identical 1B-only cache from an existing 1B+2B cache by zeroing 2B corrections."""
    from .config import config_from_dict

    p_src = Path(full_cache_npz_path)
    full_cache = load_distill_cache(p_src)
    full_meta = dict(full_cache["summary"])
    if "config" not in full_meta or "guest_spec" not in full_meta:
        raise ValueError(
            "Source cache JSON does not embed 'config' and 'guest_spec' metadata required for standalone 1B derivation."
        )
    cfg = config_from_dict(full_meta["config"])
    cfg.two_body.enabled = False
    dist_guest = GuestSpec.from_dict(full_meta["guest_spec"])
    supercell = tuple(int(x) for x in full_meta["supercell"])
    grid_dims = tuple(int(x) for x in full_meta["grid_dims"])
    struct_sha = str(full_meta.get("structure_sha256") or sha256_file(full_meta.get("cif_path")) or p_src.stem)

    key_1b = compute_distill_cache_key(
        cfg=cfg,
        structure_sha256=struct_sha,
        supercell=supercell,  # type: ignore[arg-type]
        dist_guest=dist_guest,
        grid_dims=grid_dims,  # type: ignore[arg-type]
        model_name=str(full_meta.get("model", "")),
        model_sha256=full_meta.get("model_sha256"),
    )
    out_dir = Path(cache_dir) if cache_dir is not None else p_src.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    p_npz = out_dir / f"distill_{key_1b[:16]}.npz"
    p_json = p_npz.with_suffix(".json")

    grids_u_lj = np.ascontiguousarray(full_cache["grids_u_lj"], dtype=np.float32).copy()
    gg_zero = np.zeros_like(full_cache["gg_com_lut_K"], dtype=np.float32)

    meta_1b = dict(full_meta)
    meta_1b.update({
        "distill_sha256": key_1b,
        "derived_1b_from_sha256": full_meta.get("distill_sha256"),
        "only_1b": True,
        "n_2b_evaluated": 0,
        "n_2b_train": 0,
        "n_2b_val": 0,
        "r2_2b": None,
        "mae_2b_kJ_mol": None,
        "r2_2b_deployed_holdout": None,
        "mae_2b_deployed_holdout_kJ_mol": None,
        "mae_2b_classical_holdout_kJ_mol": None,
        "r2_2b_train": None,
        "mae_2b_train_kJ_mol": None,
        "mean_offset_classical_gg_kJ_mol": None,
        "mean_offset_distilled_2b_kJ_mol": None,
        "gg_q_scale": 1.0,
        "gg_lj_scale": 1.0,
        "cv_2b": None,
        "t_mace2_s": 0.0,
        "distill_wall_s": float(full_meta.get("t_mace1_s", 0.0)) + float(full_meta.get("t_grid_render_s", 0.0)),
        "config": cfg.to_dict(),
        "arrays_sha256": {
            "grids_u_lj": sha256_bytes(grids_u_lj.tobytes()),
            "gg_com_lut_K": sha256_bytes(gg_zero.tobytes()),
        },
    })

    tmp_npz = p_npz.with_suffix(".tmp.npz")
    with tmp_npz.open("wb") as f:
        np.savez(f, grids_u_lj=grids_u_lj, gg_com_lut_K=gg_zero)
    os.replace(tmp_npz, p_npz)

    tmp_json = p_json.with_suffix(".tmp.json")
    tmp_json.write_text(json.dumps(meta_1b, indent=2), encoding="utf-8")
    os.replace(tmp_json, p_json)
    return load_distill_cache(p_npz)

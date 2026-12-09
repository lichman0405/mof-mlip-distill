"""Exact vectorized multi-image periodic minimum-image and hard-core overlap checks.

Matches ``cuda-mof-gcmc/include/hard_core.hpp`` mathematically for arbitrary
orthorhombic, hexagonal (e.g., 120 deg), and skewed triclinic cells with zero
compiled extension dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Mapping, Optional, Tuple
import numpy as np

from .guests import GuestSpec


@dataclass(frozen=True)
class HardCoreRule:
    """Continuous-coordinate hard-core overlap radii (Angstrom)."""

    fw_h_A: float = 1.20
    fw_heavy_A: float = 1.48
    gg_A: float = 0.50
    virtual_sites_excluded: bool = True

    @classmethod
    def from_dict(cls, d: Mapping[str, object]) -> "HardCoreRule":
        return cls(
            fw_h_A=float(d.get("fw_h_A", 1.20)),
            fw_heavy_A=float(d.get("fw_heavy_A", 1.48)),
            gg_A=float(d.get("gg_A", 0.50)),
            virtual_sites_excluded=bool(d.get("virtual_sites_excluded", True)),
        )


def quat_rotate_batch(quats: np.ndarray, local_xyz: np.ndarray) -> np.ndarray:
    """Rotate local vectors ``(S, 3)`` by unit quaternions ``(M, 4)`` in ``(w, x, y, z)`` order."""
    q = np.asarray(quats, dtype=np.float64).reshape(-1, 4)
    v = np.asarray(local_xyz, dtype=np.float64).reshape(-1, 3)[None, :, :]
    qxyz = q[:, 1:4][:, None, :]
    t = 2.0 * np.cross(qxyz, v)
    return v + q[:, 0:1][:, None] * t + np.cross(qxyz, t)


def state_site_positions(
    state: Mapping[str, object],
    guest: GuestSpec,
    real_only: bool = True,
) -> np.ndarray:
    """Expand a rigid-molecule state dict to Cartesian coordinates ``(N, n_sites, 3)``."""
    n = int(state["N"])
    local = guest.real_local_positions() if real_only else guest.all_local_positions()
    n_sites = local.shape[0]
    if n == 0:
        return np.zeros((0, n_sites, 3), dtype=np.float64)
    centers = np.stack(
        [
            np.asarray(state["cx"], dtype=np.float64),
            np.asarray(state["cy"], dtype=np.float64),
            np.asarray(state["cz"], dtype=np.float64),
        ],
        axis=1,
    )
    if guest.is_isotropic:
        offsets = np.broadcast_to(local[None, :, :], (n, n_sites, 3))
    elif "qw" in state:
        quats = np.stack(
            [
                np.asarray(state["qw"], dtype=np.float64),
                np.asarray(state["qx"], dtype=np.float64),
                np.asarray(state["qy"], dtype=np.float64),
                np.asarray(state["qz"], dtype=np.float64),
            ],
            axis=1,
        )
        offsets = quat_rotate_batch(quats, local)
    else:
        raise KeyError("Anisotropic guest state must provide quaternion keys 'qw', 'qx', 'qy', 'qz'.")
    return centers[:, None, :] + offsets


def cell_perp_widths(H: np.ndarray, inv_H: Optional[np.ndarray] = None) -> np.ndarray:
    """Return perpendicular inter-planar widths ``(w_a, w_b, w_c)`` for row-vector lattice matrix ``H``."""
    inv = np.linalg.inv(H) if inv_H is None else inv_H
    w = 1.0 / np.linalg.norm(inv, axis=0)
    return np.maximum(w, 1.0e-6)


def image_shifts_frac(perp_widths: np.ndarray, r_cut: float) -> np.ndarray:
    """Return exact integer lattice shifts covering every periodic image within ``r_cut``.

    Matches ``na_max = floor(0.5 + (r_cut * 1.01 + 1e-9) / perp_width)`` from ``hard_core.hpp``.
    """
    r_eff = float(r_cut) * 1.01 + 1.0e-9
    n_max = np.floor(0.5 + r_eff / np.maximum(perp_widths, 1.0e-6)).astype(np.int64)
    if n_max[0] == 0 and n_max[1] == 0 and n_max[2] == 0:
        return np.zeros((1, 3), dtype=np.float64)
    grids = np.meshgrid(
        np.arange(-int(n_max[0]), int(n_max[0]) + 1, dtype=np.float64),
        np.arange(-int(n_max[1]), int(n_max[1]) + 1, dtype=np.float64),
        np.arange(-int(n_max[2]), int(n_max[2]) + 1, dtype=np.float64),
        indexing="ij",
    )
    return np.stack(grids, axis=-1).reshape(-1, 3)


def mic_min_r2_frac_exact(
    df_raw: np.ndarray,
    H: np.ndarray,
    r_cut: float,
    perp_widths: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compute exact periodic minimum squared distance for fractional displacements ``(..., 3)`` up to ``r_cut``."""
    H = np.asarray(H, dtype=np.float64)
    perp = cell_perp_widths(H) if perp_widths is None else perp_widths
    df = np.asarray(df_raw, dtype=np.float64)
    df = df - np.floor(df + 0.5)
    shifts = image_shifts_frac(perp, r_cut)
    dr0 = df @ H
    if len(shifts) == 1:
        return np.einsum("...i,...i->...", dr0, dr0)
    shift_cart = shifts @ H
    best = np.full(df.shape[:-1], 1.0e30, dtype=np.float64)
    for sv in shift_cart:
        dr = dr0 + sv
        r2 = np.einsum("...i,...i->...", dr, dr)
        np.minimum(best, r2, out=best)
    return best


def mic_delta_cart_exact(
    d_cart_raw: np.ndarray,
    H: np.ndarray,
    inv_H: np.ndarray,
    r_cut: float,
    perp_widths: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return exact minimum-image Cartesian displacement ``(..., 3)`` and squared distance up to ``r_cut``."""
    H = np.asarray(H, dtype=np.float64)
    inv_H = np.asarray(inv_H, dtype=np.float64)
    perp = cell_perp_widths(H, inv_H) if perp_widths is None else perp_widths
    df = np.asarray(d_cart_raw, dtype=np.float64) @ inv_H
    df = df - np.floor(df + 0.5)
    dr0 = df @ H
    shifts = image_shifts_frac(perp, r_cut)
    if len(shifts) == 1:
        return dr0, np.einsum("...i,...i->...", dr0, dr0)
    shift_cart = shifts @ H
    best_r2 = np.full(df.shape[:-1], 1.0e30, dtype=np.float64)
    best_dr = np.empty_like(dr0)
    for sv in shift_cart:
        dr = dr0 + sv
        r2 = np.einsum("...i,...i->...", dr, dr)
        better = r2 < best_r2
        best_r2 = np.where(better, r2, best_r2)
        best_dr = np.where(better[..., None], dr, best_dr)
    return best_dr, best_r2


def min_periodic_distances_exact(
    pts_cart: np.ndarray,
    ref_frac: np.ndarray,
    H: np.ndarray,
    inv_H: np.ndarray,
    r_cut: float,
    chunk_size: int = 2048,
) -> np.ndarray:
    """Compute exact minimum periodic distance from points ``(M, 3)`` to ``ref_frac (R, 3)`` (exact below ``r_cut``)."""
    pts = np.asarray(pts_cart, dtype=np.float64).reshape(-1, 3)
    m = len(pts)
    if m == 0:
        return np.zeros(0, dtype=np.float64)
    if len(ref_frac) == 0:
        return np.full(m, 1.0e15, dtype=np.float64)
    H = np.asarray(H, dtype=np.float64)
    inv_H = np.asarray(inv_H, dtype=np.float64)
    perp = cell_perp_widths(H, inv_H)
    shifts_cart = image_shifts_frac(perp, r_cut) @ H
    pts_frac = pts @ inv_H
    out = np.empty(m, dtype=np.float64)
    for s0 in range(0, m, chunk_size):
        s1 = min(m, s0 + chunk_size)
        df = pts_frac[s0:s1, None, :] - ref_frac[None, :, :]
        df -= np.floor(df + 0.5)
        dr0 = df @ H
        best_r2 = np.full(s1 - s0, 1.0e30, dtype=np.float64)
        for sv in shifts_cart:
            dr = dr0 + sv.reshape(1, 1, 3)
            r2 = np.einsum("mni,mni->mn", dr, dr)
            np.minimum(best_r2, np.min(r2, axis=1), out=best_r2)
        out[s0:s1] = np.sqrt(best_r2)
    return out


def check_mol_fw_hard_core(
    site_pos_cart: np.ndarray,
    site_Z: np.ndarray,
    fw_unit_frac: np.ndarray,
    H_unit: np.ndarray,
    inv_H_unit: np.ndarray,
    rule: HardCoreRule,
    perp_unit: Optional[np.ndarray] = None,
) -> bool:
    """Return True iff any real site (or all sites if virtual excluded is False) overlaps framework strictly (r < r_cut)."""
    if len(fw_unit_frac) == 0 or len(site_pos_cart) == 0:
        return False
    perp = cell_perp_widths(H_unit, inv_H_unit) if perp_unit is None else perp_unit
    z_arr = np.asarray(site_Z, dtype=np.int32)
    mask_active = (z_arr > 0) if rule.virtual_sites_excluded else np.ones(len(z_arr), dtype=bool)
    if not np.any(mask_active):
        return False
    pos = np.asarray(site_pos_cart, dtype=np.float64)[mask_active]
    z_act = z_arr[mask_active]
    radii = np.where(z_act == 1, float(rule.fw_h_A), float(rule.fw_heavy_A))
    max_r = float(np.max(radii))
    if max_r <= 0.0:
        return False
    frac = pos @ inv_H_unit
    df = frac[:, None, :] - fw_unit_frac[None, :, :]
    r2 = mic_min_r2_frac_exact(df, H_unit, max_r, perp_widths=perp)
    return bool(np.any(r2 < (radii[:, None] ** 2)))


def check_pair_gg_hard_core(
    pos_a_cart: np.ndarray,
    pos_b_cart: np.ndarray,
    site_Z: np.ndarray,
    H_super: np.ndarray,
    inv_H_super: np.ndarray,
    rule: HardCoreRule,
    perp_super: Optional[np.ndarray] = None,
) -> bool:
    """Return True iff any pair of active sites on two guest molecules satisfies strict periodic MIC r < gg_A."""
    r_gg = float(rule.gg_A)
    if r_gg <= 0.0:
        return False
    z_arr = np.asarray(site_Z, dtype=np.int32)
    mask_active = (z_arr > 0) if rule.virtual_sites_excluded else np.ones(len(z_arr), dtype=bool)
    if not np.any(mask_active):
        return False
    pa = np.asarray(pos_a_cart, dtype=np.float64)[mask_active]
    pb = np.asarray(pos_b_cart, dtype=np.float64)[mask_active]
    perp = cell_perp_widths(H_super, inv_H_super) if perp_super is None else perp_super
    df = (pb[None, :, :] - pa[:, None, :]) @ inv_H_super
    r2 = mic_min_r2_frac_exact(df, H_super, r_gg, perp_widths=perp)
    return bool(np.any(r2 < r_gg * r_gg))


def check_state_hard_core(
    state: Mapping[str, object],
    guest: GuestSpec,
    fw_unit_frac: np.ndarray,
    H_unit: np.ndarray,
    supercell: Tuple[int, int, int],
    rule: HardCoreRule,
) -> bool:
    """Return True iff any molecule in ``state`` violates framework or guest-guest hard-core cutoffs."""
    n = int(state["N"])
    if n == 0:
        return False
    H_u = np.asarray(H_unit, dtype=np.float64)
    inv_H_u = np.linalg.inv(H_u)
    perp_u = cell_perp_widths(H_u, inv_H_u)
    sc = np.asarray(supercell, dtype=np.float64).reshape(3, 1)
    H_s = H_u * sc
    inv_H_s = np.linalg.inv(H_s)
    perp_s = cell_perp_widths(H_s, inv_H_s)

    real_only = bool(rule.virtual_sites_excluded)
    site_pos = state_site_positions(state, guest, real_only=real_only)  # (N, S, 3)
    site_Z = guest.real_atomic_numbers() if real_only else guest.all_atomic_numbers()

    # Framework check across all molecules at once
    if len(fw_unit_frac) > 0 and site_pos.shape[1] > 0:
        flat_pos = site_pos.reshape(-1, 3)
        flat_Z = np.tile(site_Z, n)
        if check_mol_fw_hard_core(flat_pos, flat_Z, fw_unit_frac, H_u, inv_H_u, rule, perp_unit=perp_u):
            return True

    # Guest-guest pair checks (vectorized over upper triangle)
    r_gg = float(rule.gg_A)
    if n >= 2 and r_gg > 0.0 and site_pos.shape[1] > 0:
        ii, jj = np.triu_indices(n, k=1)
        pa = site_pos[ii]  # (P, S, 3)
        pb = site_pos[jj]  # (P, S, 3)
        df = (pb[:, None, :, :] - pa[:, :, None, :]) @ inv_H_s
        r2 = mic_min_r2_frac_exact(df, H_s, r_gg, perp_widths=perp_s)
        if bool(np.any(r2 < r_gg * r_gg)):
            return True

    return False

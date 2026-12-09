"""Pure-NumPy evaluator for distilled 1B periodic tricubic grids + 2B residual LUT.

Note:
    The 4-point Lagrange periodic tricubic interpolant is fourth-order accurate
    for energies (``O(h^4)``), but its first derivatives are only ``C^0``-like /
    discontinuous across voxel boundaries (and switch to trilinear interpolation
    near values exceeding ``smooth_limit``). Use this surrogate for rigid-body
    energy evaluation (MC proposals, Widom insertion, site scoring, screening) —
    not for molecular dynamics or gradient-based geometry optimization.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple, Union
import numpy as np

from ._utils import convert_energy_from_K, load_framework_cif
from .distill import eval_deployed_2b_lut, load_distill_cache, unscaled_gg_pair_energy_K
from .guests import GuestSpec, load_guest, make_distilled_guest_spec
from .hard_core import (
    HardCoreRule,
    cell_perp_widths,
    check_mol_fw_hard_core,
    mic_delta_cart_exact,
    state_site_positions,
)


def _lagrange4_weights(t: np.ndarray) -> np.ndarray:
    """Return shape ``(4, M)`` 4-point Lagrange weights matching ``include/grid3d.hpp``."""
    return np.stack(
        [
            (-1.0 / 6.0) * t * (t - 1.0) * (t - 2.0),
            0.5 * (t + 1.0) * (t - 1.0) * (t - 2.0),
            -0.5 * (t + 1.0) * t * (t - 2.0),
            (1.0 / 6.0) * (t + 1.0) * t * (t - 1.0),
        ],
        axis=0,
    )


def tricubic_periodic(
    grid_zyx: np.ndarray,
    frac_xyz: np.ndarray,
    is_vdw: bool = False,
    smooth_limit: float = 5.0e4,
) -> np.ndarray:
    """Vectorized 4-point periodic 3D Lagrange tricubic interpolation matching ``include/grid3d.hpp``."""
    data = np.asarray(grid_zyx, dtype=np.float32)
    nz, ny, nx = data.shape
    f = np.asarray(frac_xyz, dtype=np.float64)
    scalar = f.ndim == 1
    f2 = f.reshape(-1, 3)

    sa = f2[:, 0] - np.floor(f2[:, 0])
    sb = f2[:, 1] - np.floor(f2[:, 1])
    sc = f2[:, 2] - np.floor(f2[:, 2])

    fx = sa * float(nx)
    fy = sb * float(ny)
    fz = sc * float(nz)

    x0 = np.floor(fx).astype(np.int64)
    y0 = np.floor(fy).astype(np.int64)
    z0 = np.floor(fz).astype(np.int64)

    tx = fx - x0.astype(np.float64)
    ty = fy - y0.astype(np.float64)
    tz = fz - z0.astype(np.float64)

    x0 = np.mod(x0, nx)
    y0 = np.mod(y0, ny)
    z0 = np.mod(z0, nz)

    offs = np.array([-1, 0, 1, 2], dtype=np.int64)[:, None]
    ix = np.mod(x0[None, :] + offs, nx)  # (4, M)
    iy = np.mod(y0[None, :] + offs, ny)
    iz = np.mod(z0[None, :] + offs, nz)

    wx = _lagrange4_weights(tx)  # (4, M)
    wy = _lagrange4_weights(ty)
    wz = _lagrange4_weights(tz)

    # Gather 4x4x4 stencil: shape (4, 4, 4, M) ordered (kz, ky, kx, m)
    patch_f32 = data[
        iz[:, None, None, :],
        iy[None, :, None, :],
        ix[None, None, :, :],
    ]
    patch = patch_f32.astype(np.float64)

    # Trilinear fallback values on the 8 inner corners (indices 1, 2)
    inner = patch[1:3, 1:3, 1:3, :]  # (2, 2, 2, M)
    d0 = inner[:, :, 0, :] * (1.0 - tx) + inner[:, :, 1, :] * tx
    d1 = d0[:, 0, :] * (1.0 - ty) + d0[:, 1, :] * ty
    trilin = d1[0, :] * (1.0 - tz) + d1[1, :] * tz

    cubic = np.einsum("zm,ym,xm,zyxm->m", wz, wy, wx, patch)
    use_trilin = np.any(np.abs(patch_f32) >= np.float32(smooth_limit), axis=(0, 1, 2))
    out = np.where(use_trilin, trilin, cubic)

    if is_vdw:
        corner_hi = np.any(patch_f32[1:3, 1:3, 1:3, :] >= np.float32(1.0e5), axis=(0, 1, 2))
        out = np.where(corner_hi | (out > 1.0e5), 1.0e6, out)

    return out[0:1].squeeze() if scalar else out


def _rotmat_to_quat(R: np.ndarray) -> np.ndarray:
    """Convert proper 3x3 rotation matrix to unit quaternion ``(w, x, y, z)``."""
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    if tr > 0.0:
        s = 2.0 * math.sqrt(tr + 1.0)
        q = np.array([0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s])
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        q = np.array([(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s])
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        q = np.array([(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s])
    else:
        s = 2.0 * math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        q = np.array([(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s])
    return q / np.linalg.norm(q)


def _fit_rigid_pose(local_xyz: np.ndarray, obs_xyz: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    """Fit ``obs_xyz ≈ center + R @ local_xyz`` returning ``(center, quat_wxyz, rmsd)``."""
    loc_mean = np.mean(local_xyz, axis=0)
    obs_mean = np.mean(obs_xyz, axis=0)
    P = local_xyz - loc_mean
    Q = obs_xyz - obs_mean
    n = len(local_xyz)
    if n == 1 or float(np.linalg.norm(P)) < 1e-12:
        q = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        center = obs_mean - loc_mean
        rmsd = float(math.sqrt(np.mean(np.sum((obs_xyz - (center + local_xyz)) ** 2, axis=1))))
        return center, q, rmsd

    svals = np.linalg.svd(P, compute_uv=False)
    if svals[1] < 1e-6:
        # Linear guest (e.g. CO2, N2, H2): align principal molecular direction
        idx_far = int(np.argmax(np.linalg.norm(P, axis=1)))
        u = P[idx_far] / np.linalg.norm(P[idx_far])
        v_norm = float(np.linalg.norm(Q[idx_far]))
        if v_norm < 1e-12:
            raise ValueError("Degenerate guest coordinates with zero bond length.")
        v = Q[idx_far] / v_norm
        dot = float(np.clip(np.dot(u, v), -1.0, 1.0))
        if dot < -1.0 + 1e-10:
            ref = np.array([1.0, 0.0, 0.0]) if abs(u[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
            axis = np.cross(u, ref)
            axis /= np.linalg.norm(axis)
            q = np.array([0.0, axis[0], axis[1], axis[2]], dtype=np.float64)
            R = 2.0 * np.outer(axis, axis) - np.eye(3)
        else:
            cross = np.cross(u, v)
            q = np.array([1.0 + dot, cross[0], cross[1], cross[2]], dtype=np.float64)
            q /= np.linalg.norm(q)
            w, x, y, z = q
            R = np.array([
                [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
            ])
    else:
        U, _, Vt = np.linalg.svd(P.T @ Q)
        d = np.linalg.det(Vt.T @ U.T)
        D = np.diag([1.0, 1.0, -1.0 if d < 0.0 else 1.0])
        R = Vt.T @ D @ U.T
        q = _rotmat_to_quat(R)

    center = obs_mean - loc_mean @ R.T
    pred = center[None, :] + local_xyz @ R.T
    rmsd = float(math.sqrt(np.mean(np.sum((obs_xyz - pred) ** 2, axis=1))))
    return center, q, rmsd


class DistilledPotential:
    """Standalone energy-only evaluator for distilled 1B tricubic grids and 2B residual LUTs."""

    def __init__(
        self,
        grids_u_lj: np.ndarray,
        gg_com_lut_K: np.ndarray,
        gg_lj_scale: float,
        gg_q_scale: float,
        gg_lut_rmin_A: float,
        gg_lut_rmax_A: float,
        r_cut_gg_A: float,
        dsf_alpha: float,
        H_unit: np.ndarray,
        supercell: Tuple[int, int, int],
        fw_unit_frac: np.ndarray,
        fw_unit_Z: np.ndarray,
        guest: GuestSpec,
        hard_core: HardCoreRule,
        meta: Optional[Dict[str, Any]] = None,
    ):
        self.grids_u_lj = np.ascontiguousarray(grids_u_lj, dtype=np.float32)
        self.gg_com_lut_K = np.ascontiguousarray(gg_com_lut_K, dtype=np.float32)
        self.gg_lj_scale = float(gg_lj_scale)
        self.gg_q_scale = float(gg_q_scale)
        self.gg_lut_rmin_A = float(gg_lut_rmin_A)
        self.gg_lut_rmax_A = float(gg_lut_rmax_A)
        self.r_cut_gg_A = float(r_cut_gg_A)
        self.dsf_alpha = float(dsf_alpha)
        self.H_unit = np.asarray(H_unit, dtype=np.float64).reshape(3, 3)
        self.inv_H_unit = np.linalg.inv(self.H_unit)
        self.perp_unit = cell_perp_widths(self.H_unit, self.inv_H_unit)
        self.supercell = (int(supercell[0]), int(supercell[1]), int(supercell[2]))
        self.H_super = self.H_unit * np.asarray(self.supercell, dtype=np.float64).reshape(3, 1)
        self.inv_H_super = np.linalg.inv(self.H_super)
        self.perp_super = cell_perp_widths(self.H_super, self.inv_H_super)
        self.fw_unit_frac = np.mod(np.asarray(fw_unit_frac, dtype=np.float64).reshape(-1, 3), 1.0)
        self.fw_unit_Z = np.asarray(fw_unit_Z, dtype=np.int32)
        self.guest = make_distilled_guest_spec(guest, max_channels=max(6, int(self.grids_u_lj.shape[0])))
        self.hard_core = hard_core
        self.meta = dict(meta) if meta is not None else {}

    @property
    def n_channels(self) -> int:
        return int(self.grids_u_lj.shape[0])

    @property
    def grid_dims(self) -> Tuple[int, int, int]:
        _, nz, ny, nx = self.grids_u_lj.shape
        return (int(nx), int(ny), int(nz))

    @classmethod
    def from_cache(
        cls,
        cache_or_path: Union[str, Path, Mapping[str, Any]],
        cif_path: Optional[Union[str, Path]] = None,
        guest: Optional[Union[str, GuestSpec]] = None,
    ) -> "DistilledPotential":
        """Load a :class:`DistilledPotential` from a ``.npz`` path or dict returned by :func:`distill`.

        Passing ``cif_path`` and ``guest`` is only needed when opening legacy ``cuda-mof-gcmc``
        caches whose JSON sidecar does not embed framework coordinates or ``guest_spec``.
        """
        cache = cache_or_path if isinstance(cache_or_path, Mapping) else load_distill_cache(cache_or_path)
        meta = cache["summary"]

        if "unit_cell_H_A" in meta and "framework_unit_atoms" in meta:
            H_unit = np.asarray(meta["unit_cell_H_A"], dtype=np.float64)
            fw_unit_frac = np.asarray(meta["framework_unit_atoms"]["frac"], dtype=np.float64)
            fw_unit_Z = np.asarray(meta["framework_unit_atoms"]["Z"], dtype=np.int32)
        else:
            src_cif = cif_path or meta.get("cif_path")
            if not src_cif or not Path(str(src_cif)).is_file():
                raise ValueError(
                    "Cache sidecar omits embedded framework atoms (legacy cuda-mof-gcmc format); "
                    "pass cif_path=... explicitly."
                )
            uc, _, _ = load_framework_cif(src_cif, use_charges=False)
            H_unit = np.asarray(uc.get_cell(), dtype=np.float64)
            fw_unit_frac = np.mod(np.asarray(uc.get_scaled_positions(), dtype=np.float64), 1.0)
            fw_unit_Z = np.asarray(uc.get_atomic_numbers(), dtype=np.int32)

        if guest is not None:
            guest_spec = load_guest(guest) if isinstance(guest, str) else guest
        elif "guest_spec" in meta:
            guest_spec = GuestSpec.from_dict(meta["guest_spec"])
        else:
            guest_spec = load_guest(str(meta["guest_name"]))

        supercell = tuple(int(x) for x in meta["supercell"])
        H_super = H_unit * np.asarray(supercell, dtype=np.float64).reshape(3, 1)
        default_rc = min(11.0, 0.48 * float(np.min(cell_perp_widths(H_super))))
        r_cut_gg = float(meta.get("r_cut_gg_A", meta.get("gg_lut_rmax_A", default_rc)))
        hard_core = HardCoreRule.from_dict(meta.get("hard_core_rule", {}))

        return cls(
            grids_u_lj=cache["grids_u_lj"],
            gg_com_lut_K=cache["gg_com_lut_K"],
            gg_lj_scale=float(cache["gg_lj_scale"]),
            gg_q_scale=float(cache["gg_q_scale"]),
            gg_lut_rmin_A=float(cache["gg_lut_rmin_A"]),
            gg_lut_rmax_A=float(cache["gg_lut_rmax_A"]),
            r_cut_gg_A=r_cut_gg,
            dsf_alpha=float(meta.get("dsf_alpha", 0.20)),
            H_unit=H_unit,
            supercell=supercell,  # type: ignore[arg-type]
            fw_unit_frac=fw_unit_frac,
            fw_unit_Z=fw_unit_Z,
            guest=guest_spec,
            hard_core=hard_core,
            meta=meta,
        )

    def eval_1b_points(
        self,
        coords: np.ndarray,
        channel: int = 0,
        fractional: bool = False,
        unit: str = "K",
        smooth_limit: float = 5.0e4,
    ) -> np.ndarray:
        """Interpolate a single 1B channel at Cartesian or unit-cell fractional points ``(M, 3)``."""
        ch = int(channel)
        if not (0 <= ch < self.n_channels):
            raise IndexError(f"channel {ch} out of range [0, {self.n_channels}).")
        pts = np.asarray(coords, dtype=np.float64)
        frac = pts if fractional else (pts @ self.inv_H_unit)
        vals = tricubic_periodic(self.grids_u_lj[ch], frac, is_vdw=False, smooth_limit=smooth_limit)
        vals = np.where(np.isfinite(vals), np.clip(vals, -2.0e5, 1.0e5), 8.0e4)
        return convert_energy_from_K(vals, unit=unit)

    def eval_1b(
        self,
        state: Mapping[str, Any],
        check_overlap: bool = True,
        unit: str = "K",
    ) -> Tuple[float, bool]:
        """Evaluate total 1-body guest-framework energy and optional continuous hard-core overlap flag."""
        n = int(state["N"])
        if n == 0:
            return 0.0, False
        site_pos = state_site_positions(state, self.guest, real_only=False)  # (N, S, 3)
        site_Z = self.guest.all_atomic_numbers()
        if check_overlap:
            flat_pos = site_pos.reshape(-1, 3)
            flat_Z = np.tile(site_Z, n)
            if check_mol_fw_hard_core(
                flat_pos, flat_Z, self.fw_unit_frac, self.H_unit, self.inv_H_unit, self.hard_core, perp_unit=self.perp_unit
            ):
                return 0.0, True

        u_total = 0.0
        for s_idx, site in enumerate(self.guest.sites):
            ch = int(site.lj_type)
            if ch < 0 or ch >= self.n_channels:
                continue
            frac = site_pos[:, s_idx, :] @ self.inv_H_unit
            vals = tricubic_periodic(self.grids_u_lj[ch], frac, is_vdw=False, smooth_limit=5.0e4)
            vals = np.where(np.isfinite(vals), np.clip(vals, -2.0e5, 1.0e5), 8.0e4)
            u_total += float(np.sum(vals))
        return float(convert_energy_from_K(u_total, unit=unit)), False

    def eval_2b(
        self,
        state: Mapping[str, Any],
        check_overlap: bool = True,
        unit: str = "K",
    ) -> Tuple[float, bool]:
        """Evaluate total 2-body guest-guest energy (scaled shifted-LJ + DSF Coulomb + COM residual LUT)."""
        n = int(state["N"])
        if n < 2:
            return 0.0, False
        centers = np.stack(
            [
                np.asarray(state["cx"], dtype=np.float64),
                np.asarray(state["cy"], dtype=np.float64),
                np.asarray(state["cz"], dtype=np.float64),
            ],
            axis=1,
        )
        if self.guest.is_isotropic:
            quats = np.tile(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float64), (n, 1))
        else:
            quats = np.stack(
                [
                    np.asarray(state["qw"], dtype=np.float64),
                    np.asarray(state["qx"], dtype=np.float64),
                    np.asarray(state["qy"], dtype=np.float64),
                    np.asarray(state["qz"], dtype=np.float64),
                ],
                axis=1,
            )

        hc = self.hard_core if check_overlap else HardCoreRule(0.0, 0.0, 0.0)
        q2_scale = self.gg_q_scale * self.gg_q_scale
        has_lut = self.gg_com_lut_K.size >= 2
        u_total = 0.0
        for i in range(n):
            for j in range(i + 1, n):
                u_lj, u_q, r_com, ov = unscaled_gg_pair_energy_K(
                    centers[i],
                    quats[i : i + 1],
                    centers[j],
                    quats[j : j + 1],
                    self.H_super,
                    self.inv_H_super,
                    self.guest,
                    r_cut_gg=self.r_cut_gg_A,
                    dsf_alpha=self.dsf_alpha,
                    hard_core=hc,
                    perp_super=self.perp_super,
                    shifted_lj=True,
                )
                if ov:
                    return 0.0, True
                e_pair = self.gg_lj_scale * u_lj + q2_scale * u_q
                if has_lut and r_com < self.r_cut_gg_A:
                    e_pair += float(
                        eval_deployed_2b_lut(r_com, self.gg_com_lut_K, self.gg_lut_rmin_A, self.gg_lut_rmax_A)
                    )
                u_total += e_pair
        return float(convert_energy_from_K(u_total, unit=unit)), False

    def eval_state(
        self,
        state: Mapping[str, Any],
        check_overlap: bool = True,
        unit: str = "K",
    ) -> Tuple[float, bool]:
        """Evaluate total distilled energy ``U_1B + U_2B`` in the requested unit."""
        u1, ov1 = self.eval_1b(state, check_overlap=check_overlap, unit="K")
        if ov1:
            return 0.0, True
        u2, ov2 = self.eval_2b(state, check_overlap=check_overlap, unit="K")
        if ov2:
            return 0.0, True
        return float(convert_energy_from_K(u1 + u2, unit=unit)), False

    def eval_ase(
        self,
        atoms: Any,
        n_framework_atoms: Optional[int] = None,
        check_overlap: bool = True,
        rigidity_tol_A: float = 0.05,
        unit: str = "K",
    ) -> Tuple[float, bool]:
        """Evaluate a supercell ``ase.Atoms`` containing rigid framework atoms followed by ``N`` guests."""
        n_fw = (
            int(n_framework_atoms)
            if n_framework_atoms is not None
            else len(self.fw_unit_Z) * int(np.prod(self.supercell))
        )
        n_rem = len(atoms) - n_fw
        local_real = self.guest.real_local_positions()
        n_real = len(local_real)
        expected_Z = self.guest.real_atomic_numbers()
        if n_rem < 0 or (n_rem % n_real) != 0:
            raise ValueError(
                f"Atoms length {len(atoms)} minus n_framework_atoms={n_fw} ({n_rem}) "
                f"is not a non-negative multiple of guest real atom count {n_real}."
            )
        n_mol = n_rem // n_real
        if n_mol == 0:
            return 0.0, False

        pos = np.asarray(atoms.get_positions(), dtype=np.float64)[n_fw:]
        Z_rem = np.asarray(atoms.get_atomic_numbers(), dtype=np.int64)[n_fw:]
        r_unwrap = max(2.5, 2.5 * self.guest.max_radius_A())
        centers = np.empty((n_mol, 3), dtype=np.float64)
        quats = np.empty((n_mol, 4), dtype=np.float64)
        for m in range(n_mol):
            sl = slice(m * n_real, (m + 1) * n_real)
            if not np.array_equal(Z_rem[sl], expected_Z):
                raise ValueError(
                    f"Guest molecule {m} has atomic numbers {Z_rem[sl].tolist()}, "
                    f"expected {expected_Z.tolist()}."
                )
            mol_pos = pos[sl].copy()
            if n_real > 1:
                deltas, _ = mic_delta_cart_exact(
                    mol_pos - mol_pos[0:1], self.H_super, self.inv_H_super, r_cut=r_unwrap, perp_widths=self.perp_super
                )
                mol_pos = mol_pos[0:1] + deltas
            c, q, rmsd = _fit_rigid_pose(local_real, mol_pos)
            if rmsd > float(rigidity_tol_A):
                raise ValueError(
                    f"Guest molecule {m} deviates from rigid geometry by RMSD={rmsd:.4f} A "
                    f"(tolerance={rigidity_tol_A:.4f} A). This surrogate only supports rigid guests."
                )
            centers[m] = c
            quats[m] = q

        state = {
            "N": n_mol,
            "cx": centers[:, 0],
            "cy": centers[:, 1],
            "cz": centers[:, 2],
            "qw": quats[:, 0],
            "qx": quats[:, 1],
            "qy": quats[:, 2],
            "qz": quats[:, 3],
        }
        return self.eval_state(state, check_overlap=check_overlap, unit=unit)

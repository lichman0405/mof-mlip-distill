"""Portable exporters for distilled 2B residual LUTs (CSV) and 1B 3D energy grids (Gaussian .cube)."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Mapping, Optional, Union
import numpy as np

from ._utils import ANGSTROM_PER_BOHR, K_TO_KJMOL, convert_energy_from_K, load_framework_cif
from .distill import load_distill_cache


def export_2b_csv(
    cache_or_path: Union[str, Path, Mapping[str, Any]],
    out_csv: Union[str, Path],
) -> Path:
    """Export the 1D 2B guest-guest COM residual LUT to a UTF-8 CSV file."""
    cache = cache_or_path if isinstance(cache_or_path, Mapping) else load_distill_cache(cache_or_path)
    lut_K = np.asarray(cache["gg_com_lut_K"], dtype=np.float64)
    r_min = float(cache["gg_lut_rmin_A"])
    r_max = float(cache["gg_lut_rmax_A"])
    r_vals = np.linspace(r_min, r_max, len(lut_K), dtype=np.float64)

    dst = Path(out_csv)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["r_com_A", "delta_u_K", "delta_u_kJ_mol"])
        for r, u_k in zip(r_vals, lut_K):
            writer.writerow([f"{r:.6f}", f"{u_k:.6f}", f"{u_k * K_TO_KJMOL:.6f}"])
    return dst


def export_1b_cube(
    cache_or_path: Union[str, Path, Mapping[str, Any]],
    channel: int,
    out_cube: Union[str, Path],
    unit: str = "kJ/mol",
    cif_path: Optional[Union[str, Path]] = None,
) -> Path:
    """Export one channel of ``grids_u_lj`` (shape ``(n_chan, nz, ny, nx)``) as a Gaussian ``.cube`` file.

    Unit-cell vectors and atomic positions are written in Bohr per the Gaussian cube specification,
    supporting orthorhombic, hexagonal, and triclinic cells directly in tools such as VESTA.
    """
    cache = cache_or_path if isinstance(cache_or_path, Mapping) else load_distill_cache(cache_or_path)
    grids = np.asarray(cache["grids_u_lj"], dtype=np.float64)
    meta = cache["summary"]
    ch = int(channel)
    n_chan, nz, ny, nx = grids.shape
    if not (0 <= ch < n_chan):
        raise IndexError(f"channel {ch} out of range [0, {n_chan}).")

    if "unit_cell_H_A" in meta and "framework_unit_atoms" in meta:
        H_unit = np.asarray(meta["unit_cell_H_A"], dtype=np.float64)
        fw_Z = np.asarray(meta["framework_unit_atoms"]["Z"], dtype=np.int32)
        fw_frac = np.asarray(meta["framework_unit_atoms"]["frac"], dtype=np.float64)
        fw_pos_A = fw_frac @ H_unit
    else:
        src_cif = cif_path or meta.get("cif_path")
        if not src_cif or not Path(str(src_cif)).is_file():
            raise ValueError(
                "Cache JSON does not embed unit-cell geometry; provide cif_path=... to export a Gaussian .cube file."
            )
        uc, _, _ = load_framework_cif(src_cif, use_charges=False)
        H_unit = np.asarray(uc.get_cell(), dtype=np.float64)
        fw_Z = np.asarray(uc.get_atomic_numbers(), dtype=np.int32)
        fw_pos_A = np.mod(np.asarray(uc.get_scaled_positions(), dtype=np.float64), 1.0) @ H_unit

    H_bohr = H_unit / ANGSTROM_PER_BOHR
    va = H_bohr[0] / float(nx)
    vb = H_bohr[1] / float(ny)
    vc = H_bohr[2] / float(nz)
    pos_bohr = fw_pos_A / ANGSTROM_PER_BOHR

    # Convert internal (nz, ny, nx) storage to Gaussian cube order (nx, ny, nz) with z fastest.
    vol = np.transpose(convert_energy_from_K(grids[ch], unit=unit), (2, 1, 0))
    guest_name = meta.get("guest_name", "guest")
    sha_short = str(meta.get("distill_sha256", ""))[:16]

    dst = Path(out_cube)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("w", encoding="utf-8") as f:
        f.write(f"mof-mlip-distill 1B grid | guest={guest_name} channel={ch} sha={sha_short}\n")
        f.write(f"Energy values in {unit}; coordinates and voxel vectors in Bohr\n")
        f.write(f"{len(fw_Z):5d} {0.0:12.6f} {0.0:12.6f} {0.0:12.6f}\n")
        f.write(f"{nx:5d} {va[0]:12.6f} {va[1]:12.6f} {va[2]:12.6f}\n")
        f.write(f"{ny:5d} {vb[0]:12.6f} {vb[1]:12.6f} {vb[2]:12.6f}\n")
        f.write(f"{nz:5d} {vc[0]:12.6f} {vc[1]:12.6f} {vc[2]:12.6f}\n")
        for z_num, xyz in zip(fw_Z, pos_bohr):
            f.write(f"{int(z_num):5d} {float(z_num):12.6f} {xyz[0]:12.6f} {xyz[1]:12.6f} {xyz[2]:12.6f}\n")
        for ix in range(nx):
            for iy in range(ny):
                row = vol[ix, iy]
                for k0 in range(0, nz, 6):
                    chunk = row[k0 : k0 + 6]
                    f.write(" ".join(f"{float(v):13.5E}" for v in chunk) + "\n")
    return dst

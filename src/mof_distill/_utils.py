"""Shared physical constants, hashing, CIF loading, and geometry helpers."""

from __future__ import annotations

import hashlib
import io
import json
import math
from pathlib import Path
import re
from typing import Any, List, Optional, Tuple, Union
import numpy as np

from .config import GridConfig
from .hard_core import cell_perp_widths

# Exact CODATA 2018 conversion constants
K_TO_KJMOL = 8.31446261815324e-3
EV_TO_K = 11604.518121550082
EV_TO_KJMOL = EV_TO_K * K_TO_KJMOL
KE_K = 167100.9558738398  # e^2 / (4 * pi * eps_0 * k_B * 1 Angstrom)
ANGSTROM_PER_BOHR = 0.529177210903

_UNIT_FACTORS_FROM_K = {
    "k": 1.0,
    "kelvin": 1.0,
    "kj/mol": K_TO_KJMOL,
    "kj_mol": K_TO_KJMOL,
    "ev": 1.0 / EV_TO_K,
}


def convert_energy_from_K(value, unit: str = "K"):
    """Convert scalar or ndarray energy from Kelvin into ``K``, ``kJ/mol``, or ``eV``."""
    key = str(unit).strip().lower()
    if key not in _UNIT_FACTORS_FROM_K:
        raise ValueError(f"Unsupported energy unit {unit!r}. Choose from 'K', 'kJ/mol', 'eV'.")
    return value * _UNIT_FACTORS_FROM_K[key]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Optional[Union[str, Path]]) -> Optional[str]:
    if not path:
        return None
    p = Path(path)
    if not p.is_file():
        return None
    h = hashlib.sha256()
    with p.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def sha256_json_obj(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def hash_state_dict(state_dict: Any) -> Optional[str]:
    """Return a deterministic ``state_dict:<sha256>`` digest for a mapping of tensors/arrays."""
    if not (hasattr(state_dict, "keys") and hasattr(state_dict, "__getitem__")):
        return None
    keys = sorted(state_dict.keys())
    if not keys:
        return None
    h = hashlib.sha256()
    for name in keys:
        val = state_dict[name]
        h.update(str(name).encode("utf-8"))
        h.update(b"\x00")
        if hasattr(val, "detach") and hasattr(val, "cpu"):
            t = val.detach().cpu().contiguous()
            h.update(f"{tuple(int(d) for d in t.shape)}:{t.dtype}:".encode("ascii"))
            try:
                h.update(t.numpy().tobytes())
            except Exception:
                import torch

                if t.numel() > 0:
                    h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(val, np.ndarray):
            arr = np.ascontiguousarray(val)
            h.update(f"{arr.shape}:{arr.dtype}:".encode("ascii"))
            h.update(arr.tobytes())
        else:
            h.update(repr(val).encode("utf-8"))
        h.update(b"\n")
    return f"state_dict:{h.hexdigest()}"


_FLOAT_TOKEN_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eEdD][+-]?\d+)?(?:\(\d+\))?$")
_CHARGE_TAGS = ("_atom_site_charge", "_atom_site_type_symbol_charge")


def _strip_malformed_cif_charges(cif_text: str) -> str:
    """Replace non-numeric tokens inside CIF ``_atom_site_charge`` loops with ``0.0``."""
    lines = cif_text.splitlines()
    out: List[str] = []
    i = 0
    n = len(lines)
    while i < n:
        stripped = lines[i].strip()
        if stripped.lower() == "loop_":
            out.append(lines[i])
            i += 1
            headers: List[str] = []
            while i < n and lines[i].strip().startswith("_"):
                headers.append(lines[i].strip().lower().split()[0])
                out.append(lines[i])
                i += 1
            charge_cols = [idx for idx, tag in enumerate(headers) if tag in _CHARGE_TAGS]
            while i < n:
                row = lines[i].strip()
                if (
                    not row
                    or row.startswith("#")
                    or row.startswith("_")
                    or row.lower() == "loop_"
                    or row.lower().startswith("data_")
                ):
                    break
                if charge_cols:
                    tokens = row.split()
                    if len(tokens) >= len(headers):
                        for col in charge_cols:
                            if not _FLOAT_TOKEN_RE.match(tokens[col]):
                                tokens[col] = "0.0"
                        out.append(" ".join(tokens))
                    else:
                        out.append(lines[i])
                else:
                    out.append(lines[i])
                i += 1
        else:
            out.append(lines[i])
            i += 1
    return "\n".join(out) + "\n"


def load_framework_cif(
    cif_path: Union[str, Path],
    use_charges: bool = False,
) -> Tuple[Any, Optional[np.ndarray], List[str]]:
    """Read a periodic structure file via ASE while tolerating missing or malformed CIF partial charges."""
    from ase.io import read as ase_read

    p = Path(cif_path)
    if not p.is_file():
        raise FileNotFoundError(f"Framework structure file not found: {p}")

    note_warnings: List[str] = []
    atoms = None
    try:
        atoms = ase_read(str(p))
    except Exception as first_err:
        if p.suffix.lower() != ".cif":
            raise
        raw_text = p.read_text(encoding="utf-8", errors="replace")
        cleaned = _strip_malformed_cif_charges(raw_text)
        if cleaned == raw_text:
            raise
        try:
            atoms = ase_read(io.StringIO(cleaned), format="cif")
            note_warnings.append(
                f"Sanitized malformed _atom_site_charge token(s) while reading '{p.name}' "
                f"(electroneutral Ewald fit does not depend on CIF partial charges)."
            )
        except Exception:
            raise first_err

    atoms.set_pbc(True)
    charges: Optional[np.ndarray] = None
    if use_charges and "initial_charges" in atoms.arrays:
        q_raw = np.asarray(atoms.arrays["initial_charges"], dtype=np.float64)
        if q_raw.shape == (len(atoms),) and np.all(np.isfinite(q_raw)) and np.any(np.abs(q_raw) > 0.0):
            charges = q_raw.copy()
        else:
            note_warnings.append(
                f"Ignored missing/non-finite initial_charges in '{p.name}' during anchor selection."
            )
    if "initial_charges" in atoms.arrays:
        del atoms.arrays["initial_charges"]
    return atoms, charges, note_warnings


def recommend_min_supercell(
    H_unit: np.ndarray,
    target_r_cut_A: float,
    min_image_fraction: float = 0.48,
) -> Tuple[int, int, int]:
    """Return smallest positive integer ``(na, nb, nc)`` with ``min_image_fraction * w_super >= target_r_cut_A``."""
    perp_u = cell_perp_widths(np.asarray(H_unit, dtype=np.float64))
    min_w = float(target_r_cut_A) / float(min_image_fraction)
    return tuple(max(1, int(math.ceil(min_w / float(w) - 1.0e-12))) for w in perp_u)  # type: ignore[return-value]


def resolve_supercell(
    H_unit: np.ndarray,
    supercell: Union[str, Tuple[int, int, int]],
    auto_min_r_cut_gg_A: float = 6.5,
    min_image_fraction: float = 0.48,
) -> Tuple[int, int, int]:
    if isinstance(supercell, str):
        if supercell.strip().lower() != "auto":
            raise ValueError(f"Unsupported supercell value {supercell!r}; expected 'auto' or (na, nb, nc).")
        return recommend_min_supercell(H_unit, auto_min_r_cut_gg_A, min_image_fraction)
    sc = tuple(int(x) for x in supercell)
    if len(sc) != 3 or any(x < 1 for x in sc):
        raise ValueError(f"Supercell must contain 3 positive integers; got {supercell!r}.")
    return sc  # type: ignore[return-value]


def compute_grid_dims(
    H_unit: np.ndarray,
    grid_cfg: GridConfig,
    n_chan: int,
) -> Tuple[Tuple[int, int, int], List[float], float]:
    """Compute ``(nx, ny, nz)``, effective axis spacings (Angstrom), and float32 array footprint (MB)."""
    lengths = np.linalg.norm(np.asarray(H_unit, dtype=np.float64), axis=1)
    if grid_cfg.dims is not None:
        dims = (int(grid_cfg.dims[0]), int(grid_cfg.dims[1]), int(grid_cfg.dims[2]))
    else:
        mult = int(grid_cfg.multiple_of)
        out: List[int] = []
        for length in lengths:
            n = int(math.ceil(float(length) / float(grid_cfg.spacing_A)))
            n = ((n + mult - 1) // mult) * mult
            out.append(max(int(grid_cfg.min_grid_dim), min(int(grid_cfg.max_grid_dim), n)))
        dims = (out[0], out[1], out[2])
    spacings = [float(length) / float(d) for length, d in zip(lengths, dims)]
    ram_mb = (int(n_chan) * dims[0] * dims[1] * dims[2] * 4) / (1024.0 * 1024.0)
    return dims, spacings, float(ram_mb)


def resolve_torch_device(device: str):
    import torch

    dev_s = str(device).strip().lower()
    if dev_s == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)

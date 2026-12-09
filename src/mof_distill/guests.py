"""Rigid guest molecule definitions, built-in presets, and YAML/JSON loader."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import yaml

# Fallback LJ parameters (eps_K, sigma_A) assigned ONLY to real guest atoms (Z > 0)
# lacking classical LJ parameters (e.g. SPC/E H) for guest-guest steric core stability.
DEFAULT_SITE_LJ: Dict[int, Tuple[float, float]] = {
    1: (15.0, 2.20),
    6: (33.0, 3.40),
    7: (36.0, 3.26),
    8: (60.0, 3.00),
    18: (119.8, 3.405),
}


@dataclass(frozen=True)
class GuestSite:
    symbol: str
    Z: int
    pos: Tuple[float, float, float]  # (x, y, z) in local COM frame (Angstrom)
    q: float
    eps_K: float
    sigma_A: float
    lj_type: int  # -1 for massless/virtual non-LJ sites (e.g. N2 COM point charge)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "symbol": str(self.symbol),
            "Z": int(self.Z),
            "pos": [float(v) for v in self.pos],
            "q": float(self.q),
            "eps_K": float(self.eps_K),
            "sigma_A": float(self.sigma_A),
            "lj_type": int(self.lj_type),
        }


@dataclass(frozen=True)
class GuestSpec:
    name: str
    formula: str
    is_isotropic: bool
    Tc_K: float
    Pc_bar: float
    omega: float
    sites: List[GuestSite]

    def real_sites(self) -> List[GuestSite]:
        return [s for s in self.sites if int(s.Z) > 0]

    def real_local_positions(self) -> np.ndarray:
        return np.array([s.pos for s in self.real_sites()], dtype=np.float64).reshape(-1, 3)

    def all_local_positions(self) -> np.ndarray:
        return np.array([s.pos for s in self.sites], dtype=np.float64).reshape(-1, 3)

    def real_atomic_numbers(self) -> np.ndarray:
        return np.array([int(s.Z) for s in self.real_sites()], dtype=np.int64)

    def all_atomic_numbers(self) -> np.ndarray:
        return np.array([int(s.Z) for s in self.sites], dtype=np.int32)

    def max_radius_A(self) -> float:
        return max((math.sqrt(sum(v * v for v in s.pos)) for s in self.sites), default=0.0)

    def to_ase_atoms(self, box_A: float = 30.0):
        from ase import Atoms

        rs = self.real_sites()
        syms = [s.symbol for s in rs]
        pos = np.array([s.pos for s in rs], dtype=np.float64) + 0.5 * float(box_A)
        atoms = Atoms(syms, positions=pos)
        atoms.set_cell([float(box_A), float(box_A), float(box_A)])
        atoms.set_pbc(True)
        return atoms

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": str(self.name),
            "formula": str(self.formula),
            "is_isotropic": bool(self.is_isotropic),
            "Tc_K": float(self.Tc_K),
            "Pc_bar": float(self.Pc_bar),
            "omega": float(self.omega),
            "sites": [s.to_dict() for s in self.sites],
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any], default_name: str = "custom") -> "GuestSpec":
        raw_sites = data.get("sites")
        if not raw_sites:
            raise ValueError("Guest specification must contain a non-empty 'sites' list.")
        lj_map: Dict[Tuple[float, float], int] = {}
        sites: List[GuestSite] = []
        for s in raw_sites:
            pos_raw = s["pos"]
            if len(pos_raw) != 3:
                raise ValueError(f"Each guest site 'pos' must have 3 coordinates; got {pos_raw!r}.")
            eps = float(s.get("eps_K", 0.0))
            sig = float(s.get("sigma_A", 0.0))
            if "lj_type" in s and s["lj_type"] is not None:
                lj_t = int(s["lj_type"])
            elif eps > 0.0 and sig > 0.0:
                key = (round(eps, 8), round(sig, 8))
                if key not in lj_map:
                    lj_map[key] = len(lj_map)
                lj_t = lj_map[key]
            else:
                lj_t = -1
            sites.append(
                GuestSite(
                    symbol=str(s.get("symbol", "X")),
                    Z=int(s.get("Z", 0)),
                    pos=(float(pos_raw[0]), float(pos_raw[1]), float(pos_raw[2])),
                    q=float(s.get("q", 0.0)),
                    eps_K=eps,
                    sigma_A=sig,
                    lj_type=lj_t,
                )
            )
        name = str(data.get("name", default_name))
        formula = str(data.get("formula", "".join(s.symbol for s in sites if s.Z > 0) or name))
        return cls(
            name=name,
            formula=formula,
            is_isotropic=bool(data.get("is_isotropic", len(sites) == 1)),
            Tc_K=float(data.get("Tc_K", 0.0)),
            Pc_bar=float(data.get("Pc_bar", 0.0)),
            omega=float(data.get("omega", 0.0)),
            sites=sites,
        )


def _centered_sites(raw_sites: List[GuestSite], masses: List[float]) -> List[GuestSite]:
    tot_m = sum(masses)
    if tot_m <= 0.0:
        return raw_sites
    com = np.sum([m * np.array(s.pos, dtype=np.float64) for s, m in zip(raw_sites, masses)], axis=0) / tot_m
    out: List[GuestSite] = []
    for s in raw_sites:
        p = tuple((np.array(s.pos, dtype=np.float64) - com).tolist())
        out.append(GuestSite(s.symbol, s.Z, (p[0], p[1], p[2]), s.q, s.eps_K, s.sigma_A, s.lj_type))
    return out


def _make_spce_h2o() -> GuestSpec:
    r_oh = 1.000
    half = math.radians(109.47 * 0.5)
    raw = [
        GuestSite("O", 8, (0.0, 0.0, 0.0), -0.8476, 78.197, 3.1656, 0),
        GuestSite("H", 1, (r_oh * math.sin(half), 0.0, r_oh * math.cos(half)), 0.4238, 0.0, 0.0, -1),
        GuestSite("H", 1, (-r_oh * math.sin(half), 0.0, r_oh * math.cos(half)), 0.4238, 0.0, 0.0, -1),
    ]
    sites = _centered_sites(raw, [15.999, 1.008, 1.008])
    return GuestSpec("h2o", "H2O", False, 647.096, 220.64, 0.344, sites)


def _make_trappe_nh3() -> GuestSpec:
    r_nh = 1.012
    sin_beta = (2.0 / math.sqrt(3.0)) * math.sin(math.radians(106.7 * 0.5))
    cos_beta = math.sqrt(max(0.0, 1.0 - sin_beta * sin_beta))
    raw = [GuestSite("N", 7, (0.0, 0.0, 0.0), -0.999, 185.0, 3.420, 0)]
    for k in range(3):
        phi = 2.0 * math.pi * k / 3.0
        raw.append(
            GuestSite(
                "H",
                1,
                (r_nh * sin_beta * math.cos(phi), r_nh * sin_beta * math.sin(phi), -r_nh * cos_beta),
                0.333,
                0.0,
                0.0,
                -1,
            )
        )
    sites = _centered_sites(raw, [14.007, 1.008, 1.008, 1.008])
    return GuestSpec("nh3", "NH3", False, 405.4, 113.33, 0.256, sites)


def _make_ch4_allatom() -> GuestSpec:
    d = 1.090 / math.sqrt(3.0)
    sites = [
        GuestSite("C", 6, (0.0, 0.0, 0.0), -0.24, 33.21, 3.500, 0),
        GuestSite("H", 1, (+d, +d, +d), +0.06, 15.10, 2.500, 1),
        GuestSite("H", 1, (+d, -d, -d), +0.06, 15.10, 2.500, 1),
        GuestSite("H", 1, (-d, +d, -d), +0.06, 15.10, 2.500, 1),
        GuestSite("H", 1, (-d, -d, +d), +0.06, 15.10, 2.500, 1),
    ]
    return GuestSpec("ch4", "CH4", False, 190.564, 45.992, 0.01142, sites)


PRESET_GUESTS: Dict[str, GuestSpec] = {
    "co2": GuestSpec(
        "co2", "CO2", False, 304.1282, 73.773, 0.22394,
        [
            GuestSite("C", 6, (0.0, 0.0, 0.0), +0.70, 27.0, 2.800, 0),
            GuestSite("O", 8, (+1.160, 0.0, 0.0), -0.35, 79.0, 3.050, 1),
            GuestSite("O", 8, (-1.160, 0.0, 0.0), -0.35, 79.0, 3.050, 1),
        ],
    ),
    "co2_epm2": GuestSpec(
        "co2_epm2", "CO2", False, 304.1282, 73.773, 0.22394,
        [
            GuestSite("C", 6, (0.0, 0.0, 0.0), +0.6512, 28.129, 2.757, 0),
            GuestSite("O", 8, (+1.160, 0.0, 0.0), -0.3256, 80.507, 3.033, 1),
            GuestSite("O", 8, (-1.160, 0.0, 0.0), -0.3256, 80.507, 3.033, 1),
        ],
    ),
    "ch4": _make_ch4_allatom(),
    "n2": GuestSpec(
        "n2", "N2", False, 126.192, 33.958, 0.0372,
        [
            GuestSite("X", 0, (0.0, 0.0, 0.0), +0.964, 0.0, 0.0, -1),
            GuestSite("N", 7, (+0.550, 0.0, 0.0), -0.482, 36.0, 3.310, 0),
            GuestSite("N", 7, (-0.550, 0.0, 0.0), -0.482, 36.0, 3.310, 0),
        ],
    ),
    "h2": GuestSpec(
        "h2", "H2", False, 33.145, 12.964, -0.219,
        [
            GuestSite("X", 0, (0.0, 0.0, 0.0), -0.936, 36.7, 2.958, 0),
            GuestSite("H", 1, (+0.370, 0.0, 0.0), +0.468, 0.0, 0.0, -1),
            GuestSite("H", 1, (-0.370, 0.0, 0.0), +0.468, 0.0, 0.0, -1),
        ],
    ),
    "ar": GuestSpec(
        "ar", "Ar", True, 150.687, 48.63, -0.00219,
        [GuestSite("Ar", 18, (0.0, 0.0, 0.0), 0.0, 119.8, 3.405, 0)],
    ),
    "h2o": _make_spce_h2o(),
    "nh3": _make_trappe_nh3(),
}


def make_distilled_guest_spec(guest: GuestSpec, max_channels: int = 6) -> GuestSpec:
    """Assign each symmetry-distinct real atom site (Z, radial distance) a distilled grid channel."""
    chan_map: Dict[Tuple[int, float], int] = {}
    new_sites: List[GuestSite] = []
    for s in guest.sites:
        if int(s.Z) <= 0:
            new_sites.append(
                GuestSite(
                    symbol=s.symbol,
                    Z=0,
                    pos=s.pos,
                    q=float(s.q),
                    eps_K=0.0,
                    sigma_A=0.0,
                    lj_type=-1,
                )
            )
            continue
        rad = round(math.sqrt(sum(v * v for v in s.pos)), 3)
        key = (int(s.Z), rad)
        if key not in chan_map:
            if len(chan_map) >= max_channels:
                raise ValueError(
                    f"Guest '{guest.name}' has more than {max_channels} distinct real-atom grid channels; "
                    f"set max_channels higher if cuda-mof-gcmc v1.4 channel limit (6) is not needed."
                )
            chan_map[key] = len(chan_map)
        eps_k = float(s.eps_K)
        sig_a = float(s.sigma_A)
        if eps_k <= 0.0 or sig_a <= 0.0:
            eps_k, sig_a = DEFAULT_SITE_LJ.get(int(s.Z), (30.0, 3.00))
        new_sites.append(
            GuestSite(
                symbol=s.symbol,
                Z=int(s.Z),
                pos=s.pos,
                q=float(s.q),
                eps_K=eps_k,
                sigma_A=sig_a,
                lj_type=chan_map[key],
            )
        )
    if not chan_map:
        raise ValueError(f"Guest '{guest.name}' has no real atoms (Z > 0).")
    return GuestSpec(
        name=guest.name,
        formula=guest.formula,
        is_isotropic=guest.is_isotropic,
        Tc_K=guest.Tc_K,
        Pc_bar=guest.Pc_bar,
        omega=guest.omega,
        sites=new_sites,
    )


def load_guest(
    name: str = "co2",
    guest_file: Union[str, Path] = "",
    inline: Optional[Dict[str, Any]] = None,
) -> GuestSpec:
    """Load a rigid guest from inline dict, YAML/JSON file, or built-in preset name."""
    if inline is not None:
        return GuestSpec.from_dict(inline, default_name="custom")
    if guest_file:
        p = Path(guest_file)
        if not p.is_file():
            raise FileNotFoundError(f"Guest definition file not found: {p}")
        text = p.read_text(encoding="utf-8")
        if p.suffix.lower() in (".yaml", ".yml"):
            data = yaml.safe_load(text)
        else:
            data = json.loads(text)
        return GuestSpec.from_dict(data, default_name=p.stem)

    key = name.strip().lower()
    if key not in PRESET_GUESTS:
        raise ValueError(f"Unknown guest preset {name!r}. Available: {sorted(PRESET_GUESTS.keys())}")
    return PRESET_GUESTS[key]

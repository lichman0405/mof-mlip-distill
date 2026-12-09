"""Target MLIP / potential-energy evaluators for rigid-guest distillation."""

from __future__ import annotations

from contextlib import contextmanager
import importlib
import math
import os
from pathlib import Path
from typing import Any, List, Mapping, Optional, Protocol, Sequence, Tuple, Union
import warnings
import numpy as np

from ._utils import EV_TO_K, hash_state_dict, load_framework_cif, resolve_torch_device, sha256_file
from .config import DistillConfig
from .guests import GuestSpec, load_guest
from .hard_core import state_site_positions


class BatchTarget(Protocol):
    """Minimal protocol required by :func:`mof_distill.distill`.

    Each entry returned by ``eval_batch(states)`` is ``(u_int_K, overlap)`` where
    ``u_int_K`` is the total host-guest + guest-guest interaction energy in Kelvin:
    ``(E_total - E_framework - N * E_isolated_guest) * EV_TO_K``.
    """

    def eval_batch(self, states: Sequence[Mapping[str, Any]]) -> List[Tuple[float, bool]]:
        ...


def _compute_model_sha256(model_file_path: Optional[str], torch_model: Any = None) -> Tuple[Optional[str], Optional[str]]:
    if model_file_path and os.path.isfile(str(model_file_path)):
        return sha256_file(str(model_file_path)), "file"
    if torch_model is not None and hasattr(torch_model, "state_dict"):
        digest = hash_state_dict(torch_model.state_dict())
        if digest is not None:
            return digest, "state_dict"
    return None, None


@contextmanager
def _torch_load_weights_only_false():
    """Scoped opt-in wrapper for loading legacy pickled checkpoints on PyTorch >= 2.6."""
    import torch

    orig_load = torch.load

    def _patched_load(*args, **kwargs):
        if kwargs.get("weights_only") is None:
            kwargs["weights_only"] = False
        return orig_load(*args, **kwargs)

    torch.load = _patched_load
    try:
        yield
    finally:
        torch.load = orig_load


class ASECalculatorTarget:
    """Wrap any ASE ``Calculator`` (MACE, SevenNet, Orb, MatterSim, LJ, etc.) as a ``BatchTarget``."""

    def __init__(
        self,
        calculator: Any,
        cif_path: Optional[Union[str, Path]] = None,
        uc_atoms: Any = None,
        supercell: Tuple[int, int, int] = (1, 1, 1),
        guest: Optional[GuestSpec] = None,
        isolated_box_A: float = 30.0,
        model_name: str = "",
        model_file_path: Optional[str] = None,
        model_sha256: Optional[str] = None,
        device: str = "cpu",
    ):
        from ase import Atoms

        if uc_atoms is None:
            if not cif_path:
                raise ValueError("ASECalculatorTarget requires either 'uc_atoms' or 'cif_path'.")
            uc_atoms, _, _ = load_framework_cif(cif_path, use_charges=False)
        else:
            uc_atoms = uc_atoms.copy()
            uc_atoms.set_pbc(True)

        self._Atoms = Atoms
        self.calculator = calculator
        self.guest = load_guest("co2") if guest is None else guest
        self.uc = uc_atoms
        self.supercell = tuple(int(x) for x in supercell)
        self.fw = uc_atoms.repeat(self.supercell)
        self.fw_symbols = self.fw.get_chemical_symbols()
        self.fw_positions = np.asarray(self.fw.get_positions(), dtype=np.float64)
        self.cell = np.asarray(self.fw.get_cell(), dtype=np.float64)
        self.guest_symbols_unit = [s.symbol for s in self.guest.real_sites()]
        self.guest_n_real = len(self.guest_symbols_unit)
        self.isolated_box_A = float(isolated_box_A)
        self.model_name = model_name or type(calculator).__name__
        self.model_file_path = str(Path(model_file_path).resolve()) if model_file_path and os.path.isfile(str(model_file_path)) else None
        self.device = resolve_torch_device(device)

        if model_sha256:
            self.model_sha256 = str(model_sha256).strip()
        else:
            cand_mod = getattr(calculator, "model", None)
            if cand_mod is None:
                mods = getattr(calculator, "models", None)
                if isinstance(mods, (list, tuple)) and mods:
                    cand_mod = mods[0]
            self.model_sha256, _ = _compute_model_sha256(self.model_file_path, cand_mod)

        fw_ref = self.fw.copy()
        fw_ref.calc = self.calculator
        self.e_fw_eV = float(fw_ref.get_potential_energy())

        g_iso = self.guest.to_ase_atoms(box_A=self.isolated_box_A)
        g_iso.calc = self.calculator
        self.e_guest_eV = float(g_iso.get_potential_energy())

        if not (math.isfinite(self.e_fw_eV) and math.isfinite(self.e_guest_eV)):
            raise RuntimeError(f"Non-finite reference energies: e_fw={self.e_fw_eV}, e_guest={self.e_guest_eV}")
        self.n_evals = 0

    def build_atoms(self, state: Mapping[str, Any]):
        n = int(state["N"])
        if n == 0:
            return self.fw.copy()
        gp = state_site_positions(state, self.guest, real_only=True).reshape(n * self.guest_n_real, 3)
        pos = np.vstack([self.fw_positions, gp])
        syms = self.fw_symbols + self.guest_symbols_unit * n
        return self._Atoms(symbols=syms, positions=pos, cell=self.cell, pbc=True)

    def eval_batch(self, states: Sequence[Mapping[str, Any]]) -> List[Tuple[float, bool]]:
        results: List[Tuple[float, bool]] = []
        for idx, st in enumerate(states):
            n = int(st["N"])
            if n == 0:
                results.append((0.0, False))
                continue
            atoms = self.build_atoms(st)
            atoms.calc = self.calculator
            e_tot = float(atoms.get_potential_energy())
            self.n_evals += 1
            if not math.isfinite(e_tot):
                results.append((float("nan"), False))
                continue
            u_int_K = (e_tot - self.e_fw_eV - n * self.e_guest_eV) * EV_TO_K
            results.append((float(u_int_K), False))
        return results

    def __call__(self, state: Mapping[str, Any]) -> Tuple[float, bool]:
        return self.eval_batch([state])[0]


class FastMaceD3Target:
    """Batched energy-only MACE + optional GPU-edge DFT-D3(BJ) evaluator caching the rigid framework graph.

    Requires optional dependencies installed via ``pip install "mof-mlip-distill[mace]"``.
    Accumulates atomic ``node_energy`` terms in FP64 even during FP32 message passing to avoid
    catastrophic cancellation when subtracting large periodic framework baseline energies.
    """

    def __init__(
        self,
        cif_path: Optional[Union[str, Path]] = None,
        supercell: Tuple[int, int, int] = (1, 1, 2),
        model: str = "medium",
        device: str = "auto",
        dispersion: bool = True,
        dispersion_xc: str = "pbe",
        guest: Optional[GuestSpec] = None,
        mace_chunk: Optional[int] = None,
        uc_atoms: Any = None,
        dtype: str = "float32",
        isolated_box_A: float = 30.0,
        weights_only_compat: bool = False,
    ):
        import torch

        try:
            from ase import Atoms
            from mace import data as mace_data
            from mace.calculators import mace_mp
            from mace.tools import torch_geometric, torch_tools
            from mace.tools import utils as mace_utils
        except ImportError as exc:
            raise ImportError(
                "FastMaceD3Target requires the optional 'mace-torch' package "
                "(and 'torch-dftd' when dispersion=True). "
                "Install them with: pip install \"mof-mlip-distill[mace]\""
            ) from exc

        dtype_norm = str(dtype).strip().lower()
        if dtype_norm not in ("float32", "float64"):
            raise ValueError(f"Unsupported FastMaceD3Target dtype={dtype!r}; expected 'float32' or 'float64'.")

        self.torch = torch
        self.Atoms = Atoms
        self.mace_data = mace_data
        self.torch_geometric = torch_geometric
        self.torch_tools = torch_tools
        self.device = resolve_torch_device(device)
        device_str = str(self.device)
        self.dtype = dtype_norm
        self.torch_dtype = torch.float64 if dtype_norm == "float64" else torch.float32
        self.np_dtype = np.float64 if dtype_norm == "float64" else np.float32
        self.use_dispersion = bool(dispersion)
        self.dispersion_xc = str(dispersion_xc)
        self.guest = load_guest("co2") if guest is None else guest
        self.guest_n_real = len(self.guest.real_sites())

        if uc_atoms is None:
            if not cif_path:
                raise ValueError("FastMaceD3Target requires either 'uc_atoms' or 'cif_path'.")
            uc_atoms, _, _ = load_framework_cif(cif_path, use_charges=False)
        else:
            uc_atoms = uc_atoms.copy()
            uc_atoms.set_pbc(True)
        self.uc = uc_atoms
        self.fw = uc_atoms.repeat(tuple(int(x) for x in supercell))
        self.n_fw = len(self.fw)

        if mace_chunk is not None:
            self.default_mace_chunk = max(1, int(mace_chunk))
        elif self.device.type == "cuda":
            tot_gb = torch.cuda.get_device_properties(self.device).total_memory / 1e9
            if tot_gb >= 20.0 and self.n_fw < 700:
                self.default_mace_chunk = 2
            elif self.n_fw >= 550:
                self.default_mace_chunk = 1
            else:
                self.default_mace_chunk = 2
        else:
            self.default_mace_chunk = 1 if self.n_fw >= 550 else 2

        try:
            if weights_only_compat:
                warnings.warn(
                    "Loading MACE checkpoint with torch.load(weights_only=False) compatibility override. "
                    "Only enable weights_only_compat=True for trusted checkpoint files.",
                    UserWarning,
                    stacklevel=2,
                )
                with _torch_load_weights_only_false():
                    calc = mace_mp(
                        model=model,
                        dispersion=self.use_dispersion,
                        dispersion_xc=self.dispersion_xc,
                        default_dtype=self.dtype,
                        device=device_str,
                    )
            else:
                calc = mace_mp(
                    model=model,
                    dispersion=self.use_dispersion,
                    dispersion_xc=self.dispersion_xc,
                    default_dtype=self.dtype,
                    device=device_str,
                )
        except Exception as exc:
            msg = str(exc)
            if "weights_only" in msg or "WeightsUnpickler" in msg or "UnpicklingError" in type(exc).__name__:
                raise RuntimeError(
                    "PyTorch blocked unpickling the MACE checkpoint under weights_only=True "
                    "(default since PyTorch 2.6). Either upgrade 'mace-torch' or, if you trust this "
                    "checkpoint file, set weights_only_compat=True (target.weights_only_compat: true in YAML)."
                ) from exc
            raise

        if self.use_dispersion:
            self.mace_calc = calc.mixer.calcs[0]
            self.d3_calc = calc.mixer.calcs[1]
        else:
            self.mace_calc = calc
            self.d3_calc = None
        self.mace_model = self.mace_calc.models[0]
        self.mace_model.eval()
        self.r_max = float(self.mace_calc.r_max)

        self.model_file_path = None
        if os.path.isfile(str(model)):
            self.model_file_path = str(Path(str(model)).resolve())
        if self.model_file_path is None:
            for obj in (self.mace_calc, calc):
                for attr in ("model_paths", "model_path", "_model_paths", "models_path"):
                    val = getattr(obj, attr, None)
                    if val:
                        cand = str(val[0]) if isinstance(val, (list, tuple)) else str(val)
                        if os.path.isfile(cand):
                            self.model_file_path = str(Path(cand).resolve())
                            break
                if self.model_file_path is not None:
                    break
        self.model_sha256, self.model_sha256_source = _compute_model_sha256(
            self.model_file_path, self.mace_model
        )
        self.keyspec = mace_data.KeySpecification(
            info_keys=self.mace_calc.info_keys,
            arrays_keys=self.mace_calc.arrays_keys,
        )

        # Precompute static rigid framework tensors and periodic fw-fw MACE graph on device
        self.cell_np = np.array(self.fw.get_cell(), dtype=self.np_dtype)
        self.cell_t = torch.tensor(self.cell_np, device=self.device, dtype=self.torch_dtype)
        inv_cell = torch.linalg.inv(self.cell_t)
        perp_w = 1.0 / torch.linalg.norm(inv_cell, dim=0)
        self.fw_pos_t = torch.tensor(self.fw.get_positions(), device=self.device, dtype=self.torch_dtype)
        self.fw_Z_t = torch.tensor(self.fw.get_atomic_numbers(), device=self.device, dtype=torch.long)
        self.pbc_t = torch.tensor([True, True, True], device=self.device, dtype=torch.bool)
        self.guest_Z_unit = torch.tensor(self.guest.real_atomic_numbers(), device=self.device, dtype=torch.long)

        mace_n_rep = [int(math.ceil(self.r_max / float(w))) + 1 for w in perp_w]
        m_S = torch.cartesian_prod(
            torch.arange(-mace_n_rep[0], mace_n_rep[0] + 1, device=self.device),
            torch.arange(-mace_n_rep[1], mace_n_rep[1] + 1, device=self.device),
            torch.arange(-mace_n_rep[2], mace_n_rep[2] + 1, device=self.device),
        ).to(self.torch_dtype)
        self.mace_S_all = m_S
        self.mace_shift_vecs = m_S @ self.cell_t
        self.mace_zero_shift_idx = int(torch.nonzero((m_S.abs().sum(dim=1) == 0), as_tuple=False)[0].item())
        self.mace_fw_ei, self.mace_fw_sh, self.mace_fw_ush = self._pair_edges_with_shifts_chunked(
            self.fw_pos_t, self.fw_pos_t, self.r_max, self.mace_shift_vecs, self.mace_zero_shift_idx,
            same_set=True, row_offset=0, col_offset=0, shift_chunk=8, S_all=self.mace_S_all,
        )

        num_z = len(self.mace_calc.z_table)
        fw_idx = mace_utils.atomic_numbers_to_indices(self.fw.get_atomic_numbers(), z_table=self.mace_calc.z_table)
        self.mace_fw_oh = torch.nn.functional.one_hot(
            torch.tensor(fw_idx, dtype=torch.long, device=self.device), num_classes=num_z
        ).to(self.torch_dtype)
        g_idx = mace_utils.atomic_numbers_to_indices(self.guest.real_atomic_numbers(), z_table=self.mace_calc.z_table)
        self.mace_g_oh_unit = torch.nn.functional.one_hot(
            torch.tensor(g_idx, dtype=torch.long, device=self.device), num_classes=num_z
        ).to(self.torch_dtype)
        heads = list(getattr(self.mace_calc, "available_heads", None) or ["Default"])
        cur_head = getattr(self.mace_calc, "head", None)
        self.mace_head_idx = int(heads.index(cur_head)) if cur_head in heads else 0

        if self.use_dispersion:
            self.rc_d3 = float(self.d3_calc.cutoff)
            n_rep = [int(math.ceil(self.rc_d3 / float(w))) + 1 for w in perp_w]
            S_all = torch.cartesian_prod(
                torch.arange(-n_rep[0], n_rep[0] + 1, device=self.device),
                torch.arange(-n_rep[1], n_rep[1] + 1, device=self.device),
                torch.arange(-n_rep[2], n_rep[2] + 1, device=self.device),
            ).to(self.torch_dtype)
            self.shift_vecs_d3 = S_all @ self.cell_t
            self.zero_shift_idx = int(torch.nonzero((S_all.abs().sum(dim=1) == 0), as_tuple=False)[0].item())
            self.fw_ei, self.fw_sp = self._pair_edges_with_shifts_chunked(
                self.fw_pos_t, self.fw_pos_t, self.rc_d3, self.shift_vecs_d3, self.zero_shift_idx,
                same_set=True, row_offset=0, col_offset=0, shift_chunk=16,
            )
        else:
            self.rc_d3 = None

        e_fw_mace, e_fw_d3 = self._eval_components_raw_batch([None])
        self.e_fw_mace_eV = float(e_fw_mace[0])
        self.e_fw_d3_eV = float(e_fw_d3[0])
        self.e_fw_eV = self.e_fw_mace_eV + self.e_fw_d3_eV

        g_iso = self.guest.to_ase_atoms(box_A=float(isolated_box_A))
        self.e_guest_mace_eV = float(self._eval_mace_only_eV([g_iso])[0])
        if self.use_dispersion:
            g_iso.calc = self.d3_calc
            self.e_guest_d3_eV = float(self.d3_calc.get_potential_energy(g_iso))
        else:
            self.e_guest_d3_eV = 0.0
        self.e_guest_eV = self.e_guest_mace_eV + self.e_guest_d3_eV
        if not (math.isfinite(self.e_fw_eV) and math.isfinite(self.e_guest_eV)):
            raise RuntimeError(f"Non-finite reference energies: e_fw={self.e_fw_eV}, e_guest={self.e_guest_eV}")
        self.n_evals = 0

    def _pair_edges_with_shifts_chunked(
        self,
        pos_row,
        pos_col,
        rc: float,
        shift_vecs,
        zero_shift_idx: int,
        same_set: bool,
        row_offset: int,
        col_offset: int,
        shift_chunk: int = 16,
        S_all=None,
    ):
        torch = self.torch
        nr, nc = pos_row.shape[0], pos_col.shape[0]
        if nr == 0 or nc == 0:
            empty_ei = torch.empty((2, 0), device=self.device, dtype=torch.long)
            empty_sh = torch.empty((0, 3), device=self.device, dtype=self.torch_dtype)
            if S_all is not None:
                return empty_ei, empty_sh, torch.empty((0, 3), device=self.device, dtype=self.torch_dtype)
            return empty_ei, empty_sh
        rc2 = float(rc) * float(rc)
        diff_base = pos_col.unsqueeze(0) - pos_row.unsqueeze(1)
        m = shift_vecs.shape[0]
        srcs, dsts, shs = [], [], []
        ushs = [] if S_all is not None else None
        self_diag = None
        if same_set:
            ii = torch.arange(nr, device=self.device).unsqueeze(1).expand(nr, nc)
            jj = torch.arange(nc, device=self.device).unsqueeze(0).expand(nr, nc)
            self_diag = ii == jj
        for s0 in range(0, m, shift_chunk):
            s1 = min(m, s0 + shift_chunk)
            sv = shift_vecs[s0:s1]
            d = diff_base.unsqueeze(0) + sv.view(-1, 1, 1, 3)
            r2 = (d * d).sum(dim=-1)
            mask = r2 < rc2
            if same_set and s0 <= zero_shift_idx < s1:
                mask[zero_shift_idx - s0] &= ~self_diag
            mm, rr, cc = torch.nonzero(mask, as_tuple=True)
            if mm.numel() > 0:
                srcs.append(rr + row_offset)
                dsts.append(cc + col_offset)
                shs.append(sv[mm])
                if ushs is not None:
                    ushs.append(S_all[s0:s1][mm])
        if not srcs:
            empty_ei = torch.empty((2, 0), device=self.device, dtype=torch.long)
            empty_sh = torch.empty((0, 3), device=self.device, dtype=self.torch_dtype)
            if S_all is not None:
                return empty_ei, empty_sh, torch.empty((0, 3), device=self.device, dtype=self.torch_dtype)
            return empty_ei, empty_sh
        ei = torch.stack([torch.cat(srcs), torch.cat(dsts)], dim=0)
        sh = torch.cat(shs, dim=0)
        if ushs is not None:
            return ei, sh, torch.cat(ushs, dim=0)
        return ei, sh

    def _eval_mace_only_eV(self, atoms_list, mace_chunk: Optional[int] = None) -> np.ndarray:
        chunk = self.default_mace_chunk if mace_chunk is None else max(1, int(mace_chunk))
        torch = self.torch
        graphs = []
        with self.torch_tools.default_dtype(self.mace_calc.default_dtype):
            for at in atoms_list:
                cfg = self.mace_data.config_from_atoms(
                    at, key_specification=self.keyspec, head_name=self.mace_calc.head
                )
                graphs.append(
                    self.mace_data.AtomicData.from_config(
                        cfg,
                        z_table=self.mace_calc.z_table,
                        cutoff=self.mace_calc.r_max,
                        heads=self.mace_calc.available_heads,
                    )
                )
        parts = []
        with torch.no_grad():
            for i0 in range(0, len(graphs), chunk):
                mb = self.torch_geometric.Batch.from_data_list(graphs[i0 : i0 + chunk]).to(self.device)
                out = self.mace_model(mb.to_dict(), compute_force=False, compute_stress=False)
                if out.get("node_energy") is not None:
                    ne = out["node_energy"].to(torch.float64)
                    es = torch.zeros(int(mb.num_graphs), device=self.device, dtype=torch.float64)
                    es.index_add_(0, mb.batch, ne)
                    parts.append(es.detach().cpu().numpy())
                else:
                    parts.append(out["energy"].detach().cpu().numpy().astype(np.float64))
        return np.concatenate(parts, axis=0)

    def _eval_mace_gpu_graphs_eV(self, guest_pos_list, mace_chunk: Optional[int] = None) -> np.ndarray:
        chunk = self.default_mace_chunk if mace_chunk is None else max(1, int(mace_chunk))
        torch = self.torch
        parts = []
        with torch.no_grad():
            for i0 in range(0, len(guest_pos_list), chunk):
                chunk_gps = guest_pos_list[i0 : i0 + chunk]
                pos_list, na_list, ei_list, sh_list, ush_list, batch_list = [], [], [], [], [], []
                ptr = [0]
                node_off = 0
                for g_idx, gp_np in enumerate(chunk_gps):
                    if gp_np is None or len(gp_np) == 0:
                        pos, na = self.fw_pos_t, self.mace_fw_oh
                        ei, sh, ush = self.mace_fw_ei, self.mace_fw_sh, self.mace_fw_ush
                    else:
                        n_mol = len(gp_np) // self.guest_n_real
                        g_pos_t = torch.tensor(gp_np, device=self.device, dtype=self.torch_dtype)
                        pos = torch.cat([self.fw_pos_t, g_pos_t], dim=0)
                        na = torch.cat([self.mace_fw_oh, self.mace_g_oh_unit.repeat(n_mol, 1)], dim=0)
                        ei_fg, sh_fg, ush_fg = self._pair_edges_with_shifts_chunked(
                            self.fw_pos_t, g_pos_t, self.r_max, self.mace_shift_vecs, self.mace_zero_shift_idx,
                            same_set=False, row_offset=0, col_offset=self.n_fw, shift_chunk=8, S_all=self.mace_S_all,
                        )
                        ei_gf = torch.stack([ei_fg[1], ei_fg[0]], dim=0)
                        ei_gg, sh_gg, ush_gg = self._pair_edges_with_shifts_chunked(
                            g_pos_t, g_pos_t, self.r_max, self.mace_shift_vecs, self.mace_zero_shift_idx,
                            same_set=True, row_offset=self.n_fw, col_offset=self.n_fw, shift_chunk=8, S_all=self.mace_S_all,
                        )
                        ei = torch.cat([self.mace_fw_ei, ei_fg, ei_gf, ei_gg], dim=1)
                        sh = torch.cat([self.mace_fw_sh, sh_fg, -sh_fg, sh_gg], dim=0)
                        ush = torch.cat([self.mace_fw_ush, ush_fg, -ush_fg, ush_gg], dim=0)
                    n_nodes = pos.shape[0]
                    pos_list.append(pos)
                    na_list.append(na)
                    ei_list.append(ei + node_off)
                    sh_list.append(sh)
                    ush_list.append(ush)
                    batch_list.append(torch.full((n_nodes,), g_idx, device=self.device, dtype=torch.long))
                    node_off += n_nodes
                    ptr.append(node_off)

                n_g = len(chunk_gps)
                batch_t = torch.cat(batch_list, dim=0)
                data_dict = {
                    "positions": torch.cat(pos_list, dim=0),
                    "node_attrs": torch.cat(na_list, dim=0),
                    "edge_index": torch.cat(ei_list, dim=1),
                    "shifts": torch.cat(sh_list, dim=0),
                    "unit_shifts": torch.cat(ush_list, dim=0),
                    "cell": self.cell_t.repeat(n_g, 1),
                    "batch": batch_t,
                    "ptr": torch.tensor(ptr, device=self.device, dtype=torch.long),
                    "head": torch.full((n_g,), self.mace_head_idx, device=self.device, dtype=torch.long),
                    "weight": torch.ones(n_g, device=self.device, dtype=self.torch_dtype),
                    "energy_weight": torch.ones(n_g, device=self.device, dtype=self.torch_dtype),
                    "forces_weight": torch.zeros(n_g, device=self.device, dtype=self.torch_dtype),
                    "stress_weight": torch.zeros(n_g, device=self.device, dtype=self.torch_dtype),
                    "virials_weight": torch.zeros(n_g, device=self.device, dtype=self.torch_dtype),
                }
                out = self.mace_model(data_dict, compute_force=False, compute_stress=False)
                if out.get("node_energy") is not None:
                    ne = out["node_energy"].to(torch.float64)
                    es = torch.zeros(n_g, device=self.device, dtype=torch.float64)
                    es.index_add_(0, batch_t, ne)
                    parts.append(es.detach().cpu().numpy())
                else:
                    parts.append(out["energy"].detach().cpu().numpy().astype(np.float64))
        return np.concatenate(parts, axis=0)

    def _maybe_release_cuda_cache(self) -> None:
        if self.device.type != "cuda":
            return
        torch = self.torch
        tot_mem = float(torch.cuda.get_device_properties(self.device).total_memory)
        res_mem = float(torch.cuda.memory_reserved(self.device))
        alloc_mem = float(torch.cuda.memory_allocated(self.device))
        if res_mem > 0.50 * tot_mem or (res_mem > 3.5e9 and res_mem > 2.5 * alloc_mem):
            torch.cuda.empty_cache()

    def _eval_components_raw_batch(self, guest_pos_list, mace_chunk: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
        torch = self.torch
        e_mace = self._eval_mace_gpu_graphs_eV(guest_pos_list, mace_chunk=mace_chunk)
        if not self.use_dispersion:
            self._maybe_release_cuda_cache()
            return e_mace, np.zeros_like(e_mace)

        e_d3 = np.zeros(len(guest_pos_list), dtype=np.float64)
        for g_idx, gp_np in enumerate(guest_pos_list):
            if gp_np is None or len(gp_np) == 0:
                Z_tot, pos_tot, ei_tot, sp_tot = self.fw_Z_t, self.fw_pos_t, self.fw_ei, self.fw_sp
            else:
                n_mol = gp_np.shape[0] // self.guest_n_real
                g_pos_t = torch.tensor(gp_np, device=self.device, dtype=self.torch_dtype)
                g_Z_t = self.guest_Z_unit.repeat(n_mol)
                Z_tot = torch.cat([self.fw_Z_t, g_Z_t], dim=0)
                pos_tot = torch.cat([self.fw_pos_t, g_pos_t], dim=0)
                ei_fg, sp_fg = self._pair_edges_with_shifts_chunked(
                    self.fw_pos_t, g_pos_t, self.rc_d3, self.shift_vecs_d3, self.zero_shift_idx,
                    same_set=False, row_offset=0, col_offset=self.n_fw, shift_chunk=16,
                )
                ei_gf = torch.stack([ei_fg[1], ei_fg[0]], dim=0)
                ei_gg, sp_gg = self._pair_edges_with_shifts_chunked(
                    g_pos_t, g_pos_t, self.rc_d3, self.shift_vecs_d3, self.zero_shift_idx,
                    same_set=True, row_offset=self.n_fw, col_offset=self.n_fw, shift_chunk=16,
                )
                ei_tot = torch.cat([self.fw_ei, ei_fg, ei_gf, ei_gg], dim=1)
                sp_tot = torch.cat([self.fw_sp, sp_fg, -sp_fg, sp_gg], dim=0)
            with torch.no_grad():
                ed = self.d3_calc.dftd_module.calc_energy_batch(
                    Z_tot, pos_tot, ei_tot, self.cell_t, self.pbc_t, sp_tot, damping="bj"
                )
            e_d3[g_idx] = float(ed[0].item())
        self._maybe_release_cuda_cache()
        return e_mace, e_d3

    def eval_batch(self, states: Sequence[Mapping[str, Any]], mace_chunk: Optional[int] = None) -> List[Tuple[float, bool]]:
        non_empty_idx: List[int] = []
        guest_pos_list: List[np.ndarray] = []
        for idx, st in enumerate(states):
            n = int(st["N"])
            if n == 0:
                continue
            gp = state_site_positions(st, self.guest, real_only=True).reshape(n * self.guest_n_real, 3)
            non_empty_idx.append(idx)
            guest_pos_list.append(gp)

        results: List[Tuple[float, bool]] = [(0.0, False)] * len(states)
        if not non_empty_idx:
            return results
        e_mace, e_d3 = self._eval_components_raw_batch(guest_pos_list, mace_chunk=mace_chunk)
        e_tot = e_mace + e_d3
        self.n_evals += len(non_empty_idx)
        for k, idx in enumerate(non_empty_idx):
            n = int(states[idx]["N"])
            et = float(e_tot[k])
            if not math.isfinite(et):
                raise RuntimeError(f"Non-finite MACE/D3 energy for batch item {idx} (N={n}): {et}")
            results[idx] = ((et - self.e_fw_eV - n * self.e_guest_eV) * EV_TO_K, False)
        return results

    def __call__(self, state: Mapping[str, Any]) -> Tuple[float, bool]:
        return self.eval_batch([state])[0]


def _import_callable(dotted_path: str):
    spec = dotted_path.strip()
    if ":" in spec:
        mod_name, attr_path = spec.split(":", 1)
    elif "." in spec:
        mod_name, attr_path = spec.rsplit(".", 1)
    else:
        raise ValueError(f"target.ase_factory must be 'module.path:CallableName'; got {dotted_path!r}.")
    obj: Any = importlib.import_module(mod_name)
    for part in attr_path.split("."):
        obj = getattr(obj, part)
    return obj


def build_target_from_config(
    cfg: DistillConfig,
    uc_atoms: Any,
    supercell: Tuple[int, int, int],
    guest: GuestSpec,
) -> BatchTarget:
    """Instantiate a ``FastMaceD3Target`` or ``ASECalculatorTarget`` described by ``cfg.target``."""
    tc = cfg.target
    if tc.backend == "mace":
        return FastMaceD3Target(
            uc_atoms=uc_atoms,
            supercell=supercell,
            model=tc.model,
            device=tc.device,
            dispersion=tc.dispersion,
            dispersion_xc=tc.dispersion_xc,
            guest=guest,
            mace_chunk=tc.mace_chunk,
            dtype=tc.dtype,
            isolated_box_A=tc.isolated_box_A,
            weights_only_compat=tc.weights_only_compat,
        )
    if tc.backend == "ase":
        if not tc.ase_factory:
            raise ValueError(
                "target.ase_factory (e.g. 'ase.calculators.lj:LennardJones' or "
                "'sevenn.calculator:SevenNetCalculator') is required when target.backend == 'ase'."
            )
        factory = _import_callable(tc.ase_factory)
        calc = factory(**dict(tc.ase_kwargs))
        return ASECalculatorTarget(
            calculator=calc,
            uc_atoms=uc_atoms,
            supercell=supercell,
            guest=guest,
            isolated_box_A=tc.isolated_box_A,
            model_name=tc.model or tc.ase_factory,
            model_file_path=tc.model if os.path.isfile(str(tc.model)) else None,
            model_sha256=tc.model_sha256,
            device=tc.device,
        )
    raise ValueError(f"Unsupported target backend: {tc.backend!r}.")

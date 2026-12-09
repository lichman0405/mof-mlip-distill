"""Command-line interface for ``mof-mlip-distill``."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Sequence
import sys

from .config import DistillConfig, dump_config_yaml, load_config
from .distill import derive_only_1b_cache, distill_from_config, load_distill_cache
from .export import export_1b_cube, export_2b_csv


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="mof-distill",
        description="Standalone 1B+2B MLIP reference-potential distillation for rigid guests in periodic frameworks.",
    )
    sub = p.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Run distillation (or reuse matching cache) from a YAML config file.")
    p_run.add_argument("config", help="Path to YAML configuration file.")
    p_run.add_argument("--force", action="store_true", help="Ignore existing cache entry and recompute.")

    p_ins = sub.add_parser("inspect", help="Print a summary of a distilled .npz/.json cache.")
    p_ins.add_argument("cache_npz", help="Path to distilled .npz file.")

    p_csv = sub.add_parser("export-2b", help="Export the 2B COM residual lookup table to CSV.")
    p_csv.add_argument("cache_npz", help="Path to distilled .npz file.")
    p_csv.add_argument("out_csv", help="Destination CSV file path.")

    p_cube = sub.add_parser("export-cube", help="Export a 1B grid channel as a Gaussian .cube file.")
    p_cube.add_argument("cache_npz", help="Path to distilled .npz file.")
    p_cube.add_argument("out_cube", help="Destination .cube file path.")
    p_cube.add_argument("--channel", type=int, default=0, help="Zero-based channel index (default: 0).")
    p_cube.add_argument("--unit", default="kJ/mol", choices=["K", "kJ/mol", "eV"], help="Energy unit (default: kJ/mol).")
    p_cube.add_argument("--cif", default=None, help="Optional framework CIF path for legacy cuda-mof-gcmc caches.")

    p_1b = sub.add_parser("derive-1b", help="Create a 1B-only cache by zeroing 2B terms from an existing 1B+2B cache.")
    p_1b.add_argument("cache_npz", help="Path to full 1B+2B distilled .npz file.")
    p_1b.add_argument("--cache-dir", default=None, help="Output directory (defaults to source cache directory).")

    p_init = sub.add_parser("init-config", help="Write a default YAML configuration file.")
    p_init.add_argument("out_yaml", help="Destination YAML file path.")
    p_init.add_argument("--backend", choices=["mace", "ase"], default="mace", help="Target backend preset.")
    return p


def _cmd_inspect(cache_npz: str) -> int:
    cache = load_distill_cache(cache_npz)
    m = cache["summary"]
    diag = m.get("diagnostics", {})
    print(f"Cache NPZ     : {cache['cache_npz_path']}")
    print(f"SHA-256       : {m.get('distill_sha256')}")
    print(f"Schema/Ver    : {m.get('schema', 'legacy')} / {m.get('version')}")
    print(f"Guest         : {m.get('guest_name')} (channels={m.get('n_chan')})")
    print(f"Supercell     : {m.get('supercell')} | Grid dims (nx,ny,nz): {m.get('grid_dims')}")
    if diag.get("actual_grid_spacing_A"):
        sp = ", ".join(f"{x:.4f}" for x in diag["actual_grid_spacing_A"])
        print(f"Grid spacing  : [{sp}] A | RAM: {diag.get('grid_ram_MB', 0.0):.1f} MB")
    print(f"Framework envs: {m.get('n_fw_envs')} | Model: {m.get('model')} (dtype={m.get('dtype')})")
    print(
        f"1B metrics    : n={m.get('n_1b_kept')}/{m.get('n_1b_evaluated')}, "
        f"R2={m.get('r2_1b'):.4f}, MAE={m.get('mae_1b_kJ_mol'):.3f} kJ/mol "
        f"(pocket {m.get('mae_pocket_kJ_mol'):.3f} kJ/mol)"
    )
    if m.get("only_1b"):
        print("2B metrics    : disabled (only_1b=True)")
    elif m.get("mae_2b_kJ_mol") is not None:
        print(
            f"2B metrics    : n={m.get('n_2b_evaluated')} (train={m.get('n_2b_train')}, val={m.get('n_2b_val')}), "
            f"s_LJ={m.get('gg_lj_scale'):.4f}, s_q={m.get('gg_q_scale'):.4f}, "
            f"R2={m.get('r2_2b'):.4f}, MAE={m.get('mae_2b_kJ_mol'):.3f} kJ/mol"
        )
        print(
            f"2B LUT        : [{m.get('gg_lut_rmin_A'):.2f}, {m.get('gg_lut_rmax_A'):.2f}] A, "
            f"bins={len(cache['gg_com_lut_K'])}, "
            f"clipped={diag.get('lut_clipped_bin_count', 0)} ({100.0 * diag.get('lut_clipped_bin_frac', 0.0):.1f}%)"
        )
    else:
        print(f"2B metrics    : identity fallback (n={m.get('n_2b_evaluated')})")

    cv = m.get("cv_2b")
    if cv:
        print(
            f"2B {cv['n_folds']}-fold CV  : "
            f"MAE={cv['mae_mean_kJ_mol']:.3f} +/- {cv['mae_std_kJ_mol']:.3f} kJ/mol "
            f"(classical {cv['classical_mae_mean_kJ_mol']:.3f} +/- {cv['classical_mae_std_kJ_mol']:.3f}), "
            f"RMSE={cv['rmse_mean_kJ_mol']:.3f} +/- {cv['rmse_std_kJ_mol']:.3f}, "
            f"R2={cv['r2_mean']:.3f} +/- {cv['r2_std']:.3f}"
        )
    if diag.get("warnings"):
        print("Warnings:")
        for w in diag["warnings"]:
            print(f"  - {w}")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command == "run":
        cfg = load_config(args.config)
        if args.force:
            cfg.output.force_recompute = True
        distill_from_config(cfg)
        return 0
    if args.command == "inspect":
        return _cmd_inspect(args.cache_npz)
    if args.command == "export-2b":
        dst = export_2b_csv(args.cache_npz, args.out_csv)
        print(f"Wrote {dst}")
        return 0
    if args.command == "export-cube":
        dst = export_1b_cube(args.cache_npz, args.channel, args.out_cube, unit=args.unit, cif_path=args.cif)
        print(f"Wrote {dst}")
        return 0
    if args.command == "derive-1b":
        out = derive_only_1b_cache(args.cache_npz, cache_dir=args.cache_dir)
        print(f"Wrote {out['cache_npz_path']}")
        return 0
    if args.command == "init-config":
        cfg = DistillConfig()
        cfg.framework.cif_path = "path/to/framework.cif"
        if args.backend == "ase":
            cfg.target.backend = "ase"
            cfg.target.model = "my-ase-calculator"
            cfg.target.ase_factory = "ase.calculators.lj:LennardJones"
            cfg.target.ase_kwargs = {"epsilon": 0.01, "sigma": 3.2, "rc": 6.0}
        dst = Path(args.out_yaml)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(dump_config_yaml(cfg), encoding="utf-8")
        print(f"Wrote template config to {dst}")
        return 0
    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    sys.exit(main())

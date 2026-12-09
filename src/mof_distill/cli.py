"""Command-line interface for ``mof-mlip-distill``."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional, Sequence
import sys

from .analysis import compare_caches, sample_adsorption_sites, widom_insertion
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

    p_widom = sub.add_parser("widom", help="Estimate Henry coefficient (K_H) and Q_st^0 via Widom insertion.")
    p_widom.add_argument("cache_npz", help="Path to distilled .npz file.")
    p_widom.add_argument("-T", "--temperature", type=float, default=298.15, help="Temperature in Kelvin (default: 298.15).")
    p_widom.add_argument("-n", "--trials", type=int, default=50_000, help="Total random insertion trials (default: 50000).")
    p_widom.add_argument("--blocks", type=int, default=5, help="Number of blocks for SEM estimation (default: 5).")
    p_widom.add_argument("--seed", type=int, default=0, help="Random seed (default: 0).")
    p_widom.add_argument("--batch-size", type=int, default=8192, help="Trial poses evaluated per batch (default: 8192).")
    p_widom.add_argument("--out-json", default=None, help="Optional path to save full JSON results.")
    p_widom.add_argument("--cif", default=None, help="Optional framework CIF path for legacy cuda-mof-gcmc caches.")
    p_widom.add_argument("--guest", default=None, help="Optional guest preset name for legacy caches.")

    p_sites = sub.add_parser("sample-sites", help="Rank and export distinct lowest-energy 1B binding poses.")
    p_sites.add_argument("cache_npz", help="Path to distilled .npz file.")
    p_sites.add_argument("-k", "--top-k", type=int, default=10, help="Maximum distinct poses to keep (default: 10).")
    p_sites.add_argument("-n", "--trials", type=int, default=20_000, help="Random trial poses to screen (default: 20000).")
    p_sites.add_argument("--min-sep", type=float, default=1.5, help="Minimum periodic COM separation in Angstrom (default: 1.5).")
    p_sites.add_argument("--seed", type=int, default=0, help="Random seed (default: 0).")
    p_sites.add_argument("-o", "--output", default=None, help="Output structure path (e.g., candidates.extxyz or site.cif).")
    p_sites.add_argument("--cif", default=None, help="Optional framework CIF path for legacy cuda-mof-gcmc caches.")
    p_sites.add_argument("--guest", default=None, help="Optional guest preset name for legacy caches.")

    p_cmp = sub.add_parser("compare", help="Compare accessible 1B grids and deployed 2B LUTs of two caches (A - B).")
    p_cmp.add_argument("cache_a", help="Path to first distilled .npz file (A).")
    p_cmp.add_argument("cache_b", help="Path to second distilled .npz file (B).")
    p_cmp.add_argument(
        "--energy-cutoff",
        type=float,
        default=10.0,
        help="Include voxels where min(U_A, U_B) <= cutoff in kJ/mol (default: 10.0).",
    )
    p_cmp.add_argument("--out-json", default=None, help="Optional path to save full JSON comparison.")

    p_init = sub.add_parser("init-config", help="Write a default YAML configuration file.")
    p_init.add_argument("out_yaml", help="Destination YAML file path.")
    p_init.add_argument("--backend", choices=["mace", "ase"], default="mace", help="Target backend preset.")
    return p


def _fmt_pm(val: Optional[float], sem: Optional[float], spec: str) -> str:
    if val is None:
        return "N/A"
    if sem is None:
        return format(val, spec)
    return f"{format(val, spec)} +/- {format(sem, spec)}"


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


def _cmd_widom(args: argparse.Namespace) -> int:
    res = widom_insertion(
        args.cache_npz,
        temperature_K=args.temperature,
        n_trials=args.trials,
        n_blocks=args.blocks,
        seed=args.seed,
        batch_size=args.batch_size,
        cif_path=args.cif,
        guest=args.guest,
    )
    print(f"Guest         : {res['guest_name']} | T = {res['temperature_K']:.2f} K | blocks = {res['n_blocks']}")
    print(f"Legal trials  : {res['n_legal']}/{res['n_trials']} ({100.0 * res['legal_fraction']:.2f}%)")
    if res["framework_density_kg_m3"] is not None:
        print(f"Density       : {res['framework_density_kg_m3']:.2f} kg/m^3 (V = {res['unit_cell_volume_A3']:.2f} A^3)")
    print(f"K_H (dimless) : {_fmt_pm(res['kh_dimensionless'], res['kh_dimensionless_sem'], '.4e')}")
    print(f"K_H           : {_fmt_pm(res['kh_mol_kg_pa'], res['kh_mol_kg_pa_sem'], '.4e')} mol/(kg*Pa)")
    print(f"K_H           : {_fmt_pm(res['kh_mmol_g_bar'], res['kh_mmol_g_bar_sem'], '.4e')} mmol/(g*bar)")
    print(f"Q_st^0        : {_fmt_pm(res['qst0_kJ_mol'], res['qst0_kJ_mol_sem'], '.3f')} kJ/mol")
    if res["min_energy_kJ_mol"] is not None:
        print(f"Min U_1B      : {res['min_energy_kJ_mol']:.3f} kJ/mol")
    if args.out_json:
        dst = Path(args.out_json)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(f"Wrote {dst}")
    return 0


def _cmd_sample_sites(args: argparse.Namespace) -> int:
    res = sample_adsorption_sites(
        args.cache_npz,
        top_k=args.top_k,
        n_trials=args.trials,
        min_sep_A=args.min_sep,
        seed=args.seed,
        out_path=args.output,
        cif_path=args.cif,
        guest=args.guest,
    )
    cands = res["candidates"]
    print(
        f"Found {len(cands)} distinct site(s) (requested {res['top_k_requested']}, min_sep={res['min_sep_A']:.2f} A) "
        f"from {res['n_legal']}/{res['n_trials']} legal trials:"
    )
    for c in cands:
        fx, fy, fz = c["center_frac"]
        print(f"  #{c['rank']:02d}  U_1B = {c['u_1b_kJ_mol']:8.3f} kJ/mol  frac = ({fx:.4f}, {fy:.4f}, {fz:.4f})")
    if res["written_files"]:
        if len(res["written_files"]) == 1:
            print(f"Wrote {res['written_files'][0]}")
        else:
            print(f"Wrote {len(res['written_files'])} files: {res['written_files'][0]} .. {res['written_files'][-1]}")
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    res = compare_caches(args.cache_a, args.cache_b, energy_cutoff_kJ_mol=args.energy_cutoff)
    print(f"Cache A : {res['cache_a']['model']} ({str(res['cache_a']['sha256'] or '')[:16]}, guest={res['cache_a']['guest']})")
    print(f"Cache B : {res['cache_b']['model']} ({str(res['cache_b']['sha256'] or '')[:16]}, guest={res['cache_b']['guest']})")
    if not res["same_structure"] or not res["same_guest"]:
        print("Warning : caches differ in structure_sha256 and/or guest_name.")
    print(f"1B grid diff (A - B, min(U_A, U_B) <= {res['energy_cutoff_kJ_mol']:.1f} kJ/mol, shape={res['grid_shape']}):")
    for ch in res["channels"]:
        if ch["n_voxels"] == 0:
            print(f"  ch {ch['channel']} ({ch['symbol']}): 0 voxels within cutoff")
            continue
        r_str = "N/A" if ch["pearson_r"] is None else f"{ch['pearson_r']:.4f}"
        print(
            f"  ch {ch['channel']} ({ch['symbol']}): {100.0 * ch['voxel_fraction']:5.1f}% voxels | "
            f"mean={ch['mean_diff_kJ_mol']:+.3f}, MAE={ch['mae_kJ_mol']:.3f}, "
            f"RMSE={ch['rmse_kJ_mol']:.3f}, max|d|={ch['max_abs_diff_kJ_mol']:.3f} kJ/mol, r={r_str}"
        )
    tb = res["two_body"]
    print(
        f"2B scale: s_LJ {tb['gg_lj_scale_a']:.4f} vs {tb['gg_lj_scale_b']:.4f} | "
        f"s_q {tb['gg_q_scale_a']:.4f} vs {tb['gg_q_scale_b']:.4f}"
    )
    if tb["lut_diff"] is not None:
        ld = tb["lut_diff"]
        print(
            f"2B LUT  : [{ld['r_range_A'][0]:.2f}, {ld['r_range_A'][1]:.2f}] A | "
            f"mean={ld['mean_diff_kJ_mol']:+.3f}, MAE={ld['mae_kJ_mol']:.3f}, "
            f"RMSE={ld['rmse_kJ_mol']:.3f}, max|d|={ld['max_abs_diff_kJ_mol']:.3f} kJ/mol"
        )
    if args.out_json:
        dst = Path(args.out_json)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(f"Wrote {dst}")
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
    if args.command == "widom":
        return _cmd_widom(args)
    if args.command == "sample-sites":
        return _cmd_sample_sites(args)
    if args.command == "compare":
        return _cmd_compare(args)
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

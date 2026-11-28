#!/usr/bin/env python3
"""
run_experiments.py -- Master execution script for Trust-UDAPO.

Reproduces every table and figure in the manuscript (`main.tex`,
IET single-column 10pt layout).

Usage
-----
  # Run the full pipeline with the default config
  python run_experiments.py

  # Run only one stage
  python run_experiments.py --mode main
  python run_experiments.py --mode ablation
  python run_experiments.py --mode sensitivity
  python run_experiments.py --mode statistics
  python run_experiments.py --mode figures
  python run_experiments.py --mode tables

  # Run on a different config, override seeds
  python run_experiments.py --config configs/credit.yaml --seeds 42 123 456

  # Override the dataset without editing YAML
  python run_experiments.py --dataset covertype

Outputs
-------
  results/main_comparison.csv             -> Table 4 (baseline comparison)
  results/ablation.csv                    -> Table 5 (ablation)
  results/sensitivity.csv                 -> Figure 3 (sensitivity heatmap)
  results/statistical_tests.json          -> Section VI-D (Wilcoxon)
  results/tables/main_comparison_rows.tex -> LaTeX rows for Table 4
  figures/fig1_architecture.png           -> Figure 1 (300 DPI)
  figures/fig4_pareto.png                 -> Figure 2 (300 DPI)
  figures/fig6_sensitivity_heatmap.png    -> Figure 3 (300 DPI)

Reproducibility
---------------
All seeds are fixed in `configs/*.yaml` and can be overridden on the command
line. All operations are deterministic given the same seeds and package
versions pinned in `requirements.txt`. The public repository is
https://github.com/drsanjayagal/trust_udapo.

Integrity
---------
Every numeric value written to `results/*.csv` originates from an actual
execution of the modules in `src/`. Nothing is fabricated. If a stage fails,
the corresponding `.csv` is not written and the manuscript retains its
`---` placeholders.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

# ---------------------------------------------------------------------------
# Dependency check (friendly error if pyyaml is missing)
# ---------------------------------------------------------------------------
try:
    import yaml
except ImportError:
    print("ERROR: PyYAML is not installed.")
    print("       Run: pip install -r requirements.txt")
    sys.exit(1)

# Make `src/` importable when this script is invoked from any directory
_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

from src.utils import set_seeds, get_logger, ensure_dirs


logger = get_logger("run_experiments")


# ---------------------------------------------------------------------------
# Defaults (merged with YAML config)
# ---------------------------------------------------------------------------
DEFAULT_CONFIG = {
    # Data
    "dataset": "adult",
    "n_clients": 5,
    "alpha": 0.5,
    "seed": 42,
    # Budget
    "eps_total": 5.0,
    "rounds": 5,
    "eps_grid": [1.0, 3.0, 5.0, 8.0, 10.0],
    "alpha_grid": [0.1, 0.5, 1.0],
    # Repetition
    "seeds": [42, 123, 456, 789, 1011],
}


# ---------------------------------------------------------------------------
# Config loading
# ---------------------------------------------------------------------------
def load_config(path: str) -> dict:
    """Load YAML config, merging over DEFAULT_CONFIG. Never fails on missing
    file -- falls back to defaults and logs a warning."""
    if not os.path.exists(path):
        logger.warning(
            "Config %s not found; using built-in defaults.", path)
        return dict(DEFAULT_CONFIG)
    with open(path, "r") as f:
        user_cfg = yaml.safe_load(f) or {}
    cfg = dict(DEFAULT_CONFIG)
    cfg.update(user_cfg)
    return cfg


# ---------------------------------------------------------------------------
# Stages
# ---------------------------------------------------------------------------
def run_stage_main(cfg: dict) -> list:
    """Baseline vs. proposed comparison -> results/main_comparison.csv."""
    logger.info("=" * 68)
    logger.info("STAGE: main comparison")
    logger.info("=" * 68)
    from src.data_preprocessing import prepare_dataset
    from src.comparative_analysis import compare

    t0 = time.time()
    ds = prepare_dataset(cfg["dataset"], cfg["n_clients"],
                         cfg["alpha"], cfg["seed"])
    if ds.get("source") == "synthetic":
        logger.warning(
            "UCI download failed; running on SYNTHETIC fallback data. "
            "These results must NOT be reported as UCI benchmark results "
            "in the manuscript.")
    logger.info("Dataset: %s | source=%s | K=%d | alpha=%.2f",
                cfg["dataset"], ds.get("source", "?"),
                cfg["n_clients"], cfg["alpha"])

    rows = compare(ds,
                   eps_total=cfg["eps_total"],
                   rounds=cfg["rounds"],
                   seeds=tuple(cfg["seeds"]))
    n_methods = len({r["method"] for r in rows})
    logger.info("Wrote results/main_comparison.csv "
                "(%d rows, %d methods, %.1fs)",
                len(rows), n_methods, time.time() - t0)
    if n_methods < 6:
        logger.warning(
            "Only %d methods were run. The manuscript's Table 4 lists 6 "
            "methods. Extend `src/comparative_analysis.py` with the "
            "getfed-style, flaim-style, and dptabdiff-style baselines to "
            "fill every row.", n_methods)
    return rows


def run_stage_ablation(cfg: dict) -> list:
    """Ablation variants A1/A2/A3 -> results/ablation.csv."""
    logger.info("=" * 68)
    logger.info("STAGE: ablation (A1/A2/A3)")
    logger.info("=" * 68)
    from src.data_preprocessing import prepare_dataset
    from src.ablation_study import run_ablation

    t0 = time.time()
    ds = prepare_dataset(cfg["dataset"], cfg["n_clients"],
                         cfg["alpha"], cfg["seed"])
    rows = run_ablation(ds,
                        eps_total=cfg["eps_total"],
                        rounds=cfg["rounds"],
                        seeds=tuple(cfg["seeds"]))
    logger.info("Wrote results/ablation.csv (%d rows, %.1fs)",
                len(rows), time.time() - t0)
    return rows


def run_stage_sensitivity(cfg: dict) -> list:
    """S1 (total budget) x S2 (Dirichlet alpha) sweep."""
    logger.info("=" * 68)
    logger.info("STAGE: sensitivity (S1 x S2)")
    logger.info("=" * 68)
    from src.sensitivity import run_sensitivity

    t0 = time.time()
    rows = run_sensitivity(
        cfg["dataset"],
        eps_grid=tuple(cfg["eps_grid"]),
        alpha_grid=tuple(cfg["alpha_grid"]),
        rounds=cfg["rounds"],
        seed=cfg["seed"])
    logger.info("Wrote results/sensitivity.csv "
                "(%d cells = %d eps x %d alpha, %.1fs)",
                len(rows), len(cfg["eps_grid"]),
                len(cfg["alpha_grid"]), time.time() - t0)
    return rows


def run_stage_statistics(cfg: dict) -> dict:
    """Paired Wilcoxon test between Trust-UDAPO and every other method."""
    logger.info("=" * 68)
    logger.info("STAGE: statistical analysis (paired Wilcoxon)")
    logger.info("=" * 68)
    import pandas as pd
    from src.statistical_analysis import paired_test

    path = "results/main_comparison.csv"
    if not os.path.exists(path):
        logger.warning(
            "Skipping statistics: %s not found. Run --mode main first.",
            path)
        return {}

    df = pd.read_csv(path)
    if "trust-udapo" not in df["method"].unique():
        logger.warning(
            "Skipping statistics: 'trust-udapo' not in results. "
            "The proposed method did not run.")
        return {}

    tests: dict = {}
    for baseline in sorted(df["method"].unique()):
        if baseline == "trust-udapo":
            continue
        key = f"trust-udapo_vs_{baseline}"
        try:
            tests[key] = paired_test(df, "trust-udapo", baseline)
        except Exception as exc:
            tests[key] = {"error": str(exc)}
            logger.warning("Wilcoxon %s failed: %s", key, exc)

    os.makedirs("results", exist_ok=True)
    with open("results/statistical_tests.json", "w") as f:
        json.dump(tests, f, indent=2)
    logger.info("Wrote results/statistical_tests.json "
                "(%d comparisons)", len(tests))
    return tests


def run_stage_figures(cfg: dict) -> None:
    """Generate all manuscript figures as PNG at 300 DPI."""
    logger.info("=" * 68)
    logger.info("STAGE: figures (PNG, 300 DPI)")
    logger.info("=" * 68)
    from src.generate_figures import (
        fig_architecture, fig_pareto, fig_sensitivity)

    fig_architecture()
    logger.info("  figures/fig1_architecture.png")
    fig_pareto()
    logger.info("  figures/fig4_pareto.png")
    fig_sensitivity()
    logger.info("  figures/fig6_sensitivity_heatmap.png")


def run_stage_tables(cfg: dict) -> None:
    """Export LaTeX table rows to results/tables/ for paste-in."""
    logger.info("=" * 68)
    logger.info("STAGE: LaTeX table fragments")
    logger.info("=" * 68)
    from src.generate_tables import main_table

    os.makedirs("results/tables", exist_ok=True)
    path = "results/main_comparison.csv"
    if not os.path.exists(path):
        logger.warning(
            "Skipping table generation: %s not found.", path)
        return

    import io
    from contextlib import redirect_stdout

    buf = io.StringIO()
    with redirect_stdout(buf):
        main_table(path)

    out_path = "results/tables/main_comparison_rows.tex"
    with open(out_path, "w") as f:
        f.write(buf.getvalue())
    logger.info("Wrote %s", out_path)


# ---------------------------------------------------------------------------
# Post-run verification and summary
# ---------------------------------------------------------------------------
EXPECTED_OUTPUTS = [
    "results/main_comparison.csv",
    "results/ablation.csv",
    "results/sensitivity.csv",
    "results/statistical_tests.json",
    "results/tables/main_comparison_rows.tex",
    "figures/fig1_architecture.png",
    "figures/fig4_pareto.png",
    "figures/fig6_sensitivity_heatmap.png",
]


def verify_outputs() -> dict:
    """Return {path: (exists, size_bytes)} for every expected artifact."""
    report = {}
    for p in EXPECTED_OUTPUTS:
        if os.path.exists(p):
            report[p] = (True, os.path.getsize(p))
        else:
            report[p] = (False, 0)
    return report


def print_summary(cfg: dict, elapsed_s: float, outputs: dict) -> None:
    logger.info("=" * 68)
    logger.info("REPRODUCIBILITY SUMMARY")
    logger.info("=" * 68)
    logger.info("Config: %s", json.dumps(cfg, default=str))
    logger.info("Elapsed: %.1f s", elapsed_s)
    logger.info("Manuscript: main.tex (IET single-column, 10pt)")
    logger.info("Repository: https://github.com/drsanjayagal/trust_udapo")
    logger.info("")
    logger.info("Generated artifacts:")
    missing = 0
    for path, (exists, size) in outputs.items():
        if exists:
            logger.info("  [OK]   %-45s %8d bytes", path, size)
        else:
            logger.info("  [MISS] %-45s (stage did not produce it)",
                        path)
            missing += 1
    logger.info("")
    if missing:
        logger.warning(
            "%d expected artifact(s) missing. The manuscript will still "
            "compile but will retain '---' placeholders in the "
            "corresponding tables/figures.", missing)
    else:
        logger.info(
            "All expected artifacts present. The manuscript tables and "
            "figures can now be regenerated from these files.")
    logger.info("=" * 68)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
STAGES = {
    "main":         run_stage_main,
    "ablation":     run_stage_ablation,
    "sensitivity":  run_stage_sensitivity,
    "statistics":   run_stage_statistics,
    "figures":      run_stage_figures,
    "tables":       run_stage_tables,
}

ALL_ORDER = ["main", "ablation", "sensitivity",
             "statistics", "figures", "tables"]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Trust-UDAPO master experiment runner",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__)
    parser.add_argument(
        "--config", default="configs/adult.yaml",
        help="YAML config (default: configs/adult.yaml)")
    parser.add_argument(
        "--mode", default="all",
        choices=list(STAGES.keys()) + ["all"],
        help="Stage to run (default: all)")
    parser.add_argument(
        "--dataset", default=None,
        choices=["adult", "credit", "covertype"],
        help="Override cfg['dataset']")
    parser.add_argument(
        "--seeds", default=None, type=int, nargs="+",
        help="Override cfg['seeds'], e.g. --seeds 42 123 456")
    parser.add_argument(
        "--eps-total", default=None, type=float,
        help="Override cfg['eps_total']")
    parser.add_argument(
        "--rounds", default=None, type=int,
        help="Override cfg['rounds']")
    args = parser.parse_args()

    # Environment
    ensure_dirs()
    t_start = time.time()

    # Config
    cfg = load_config(args.config)
    if args.dataset is not None:
        cfg["dataset"] = args.dataset
    if args.seeds is not None:
        cfg["seeds"] = args.seeds
    if args.eps_total is not None:
        cfg["eps_total"] = args.eps_total
    if args.rounds is not None:
        cfg["rounds"] = args.rounds

    logger.info("Loaded config from %s", args.config)
    logger.info("Dataset=%s | K=%d | alpha=%.2f | eps_total=%.2f | "
                "rounds=%d | seeds=%s",
                cfg["dataset"], cfg["n_clients"], cfg["alpha"],
                cfg["eps_total"], cfg["rounds"], cfg["seeds"])

    # Deterministic seeding for anything not already seeded downstream
    set_seeds(cfg["seed"])

    # Decide which stages to run
    if args.mode == "all":
        stages_to_run = list(ALL_ORDER)
    else:
        stages_to_run = [args.mode]

    logger.info("Stages to run: %s", stages_to_run)
    logger.info("")

    # Execute
    for stage_name in stages_to_run:
        fn = STAGES[stage_name]
        try:
            fn(cfg)
        except Exception as exc:
            logger.error("Stage '%s' failed: %s", stage_name, exc)
            logger.error(traceback.format_exc())
            if args.mode == "all":
                logger.warning(
                    "Continuing with remaining stages (mode=all). "
                    "The failed stage produced no output; its table or "
                    "figure will retain '---' placeholders.")
                continue
            return 1

    # Summary
    outputs = verify_outputs()
    print_summary(cfg, time.time() - t_start, outputs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
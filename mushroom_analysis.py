#!/usr/bin/env python3
"""Run the original mushroom edibility classification and missing-data study."""
import argparse
import os
import shutil
from pathlib import Path

from mushroom_study.baseline import baseline_imputation
from mushroom_study.data import extract_partitions
from mushroom_study.evaluation import write_heldout_intervals
from mushroom_study.features import feature_analysis
from mushroom_study.robustness import robustness_inputs
from mushroom_study.r_runner import run_r

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", choices=["all","imputation","baseline","robustness","features","final"], default="all")
    parser.add_argument("--workdir", type=Path, default=Path("."))
    parser.add_argument("--archive", type=Path, help="Original imputed_datasets.zip")
    parser.add_argument("--raw-csv", type=Path, help="Optional raw UCI CSV with poisonous labels")
    args=parser.parse_args()
    raw=str(args.raw_csv.resolve()) if args.raw_csv else None
    archive=args.archive.resolve() if args.archive else None
    # If provided beside the command, preserve the existing original partition file.
    if archive is None and Path("imputed_datasets.zip").is_file():
        archive=Path("imputed_datasets.zip").resolve()
    args.workdir.mkdir(parents=True, exist_ok=True)
    os.chdir(args.workdir)
    dest=Path("imputed_datasets.zip").resolve()
    if archive is not None and archive != dest:
        if dest.exists() and archive.read_bytes() != dest.read_bytes():
            raise ValueError("Different archive already exists in workdir; use a new directory")
        if not dest.exists(): shutil.copy2(archive, dest)
    if args.stage in ("all","imputation"):
        baseline_imputation(raw)
    if not dest.exists():
        if args.stage == "baseline": baseline_imputation(raw)
        else: parser.error("Supply the imputed archive or run --stage imputation first")
    D=extract_partitions()
    if args.stage in ("all","baseline"):
        run_r("baseline")
        run_r("group-baseline")
    if args.stage in ("all","robustness"):
        robustness_inputs(raw)
        run_r("robustness")
        run_r("group-robustness")
    if args.stage in ("all","features"):
        feature_analysis(D, Path("post_presentation"))
    if args.stage == "final":
        run_r("final")
        write_heldout_intervals()

if __name__ == "__main__":
    main()

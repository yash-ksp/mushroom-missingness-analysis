"""Run the separate R scripts in a fresh R session for each modeling stage."""

import shutil
import subprocess
from pathlib import Path

def run_r(stage):
    if shutil.which("Rscript") is None:
        raise RuntimeError("Rscript not found; install R and the packages in README.md.")
    script = Path(__file__).resolve().parents[1] / "r" / "run.R"
    subprocess.run(["Rscript", str(script), stage], check=True)

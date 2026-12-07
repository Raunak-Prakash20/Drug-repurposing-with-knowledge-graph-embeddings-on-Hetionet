"""Single-command entrypoint for the EGFR + hERG drug repurposing pipeline."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def run_step(script: Path) -> None:
    print(f"\n>>> Running {script} ...")
    proc = subprocess.run([sys.executable, str(script)], check=False)
    if proc.returncode != 0:
        raise SystemExit(proc.returncode)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the EGFR + hERG repurposing pipeline.")
    parser.add_argument(
        "--from-raw",
        action="store_true",
        help="Re-fetch ChEMBL datasets and re-curate before training (defaults to using data/curated/).",
    )
    args = parser.parse_args()

    if args.from_raw:
        run_step(Path("src/fetch_chembl.py"))
        run_step(Path("src/curate_and_featurize.py"))

    run_step(Path("src/train_models.py"))
    run_step(Path("src/repurpose_screen.py"))


if __name__ == "__main__":
    main()

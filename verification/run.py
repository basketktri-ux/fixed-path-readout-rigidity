"""Run the scalar certificates and optional numerical replications."""

import argparse
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
SCALAR = (
    "bounds",
    "high",
    "exact_check",
    "recheck_high",
    "values",
    "trine_determinant",
    "calibration",
)
NUMERICAL = (
    "phase_checks",
    "readout_checks",
    "operational_checks",
    "stability_checks",
    "moments",
    "check_results",
)


def execute(script, *args, stdout=None):
    print(f"\n--- {script}.py ---", flush=True)
    subprocess.run(
        [sys.executable, "-B", str(HERE / (script + ".py")), *args],
        check=True,
        stdout=stdout,
        cwd=HERE,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--all", action="store_true", help="also run the NumPy and SciPy checks"
    )
    ap.add_argument(
        "--search",
        action="store_true",
        help="include --all and repeat all 640 local starts",
    )
    options = ap.parse_args()
    for script in SCALAR:
        execute(script)
    if options.all or options.search:
        for script in NUMERICAL:
            execute(script)
    if options.search:
        with TemporaryDirectory() as work:
            result = Path(work) / "repeated-search.json"
            with result.open("wb") as out:
                execute("search_trine", stdout=out)
            execute("check_results", str(result))
    print("\nAll requested checks passed.")


if __name__ == "__main__":
    main()

"""Run the Zippto Night Owl analytics pipeline in order.

If data/raw/orders.csv is absent (it is git-ignored due to size), Steps 01 and 02
are skipped cleanly and Step 03 re-runs against the committed Parquet tables.
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW_ORDERS = ROOT / "data" / "raw" / "orders.csv"

STEPS = [
    ("scripts/01_clean_data.py", True),
    ("scripts/02_unit_economics.py", True),
    ("scripts/03_experiment.py", False),
]


def main() -> None:
    has_raw = RAW_ORDERS.exists()
    if not has_raw:
        print(
            "[INFO] data/raw/orders.csv not found (git-ignored). "
            "Skipping 01_clean_data.py and 02_unit_economics.py; using committed data/processed/."
        )

    for script_rel, needs_raw in STEPS:
        if needs_raw and not has_raw:
            continue
        script_path = ROOT / script_rel
        print(f"\n=== Running {script_rel} ===")
        subprocess.run([sys.executable, str(script_path)], check=True, cwd=str(ROOT))

    print("\nPipeline complete.")


if __name__ == "__main__":
    main()
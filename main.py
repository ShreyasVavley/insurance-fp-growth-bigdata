"""End-to-end CLI pipeline for Insurance Classification & Prediction using FP-Growth & Big Data Tools."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

LIBS_DIR = Path(__file__).resolve().parent / ".libs"
if LIBS_DIR.exists() and str(LIBS_DIR) not in sys.path:
    sys.path.insert(0, str(LIBS_DIR))

from server import write_static_dashboard
from src.bigdata_etl import run_bigdata_etl
from src.classification_models import run_training_pipeline
from src.config import DEFAULT_NUM_RECORDS, DEFAULT_PARTITIONS, MIN_CONFIDENCE, MIN_SUPPORT
from src.data_generator import generate_insurance_dataset


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Insurance Classification & Prediction using FP-Growth and Big Data Tools"
    )
    parser.add_argument("--records", type=int, default=DEFAULT_NUM_RECORDS, help="Number of insurance records to generate")
    parser.add_argument("--partitions", type=int, default=DEFAULT_PARTITIONS, help="Number of Parquet partitions")
    parser.add_argument("--min-support", type=float, default=MIN_SUPPORT, help="FP-Growth minimum support")
    parser.add_argument("--min-confidence", type=float, default=MIN_CONFIDENCE, help="FP-Growth minimum confidence")
    parser.add_argument("--skip-gen", action="store_true", help="Skip synthetic dataset generation")
    args = parser.parse_args()

    if not args.skip_gen:
        print(f"[1/4] Generating {args.records:,} insurance records across {args.partitions} Parquet partitions...")
        gen_info = generate_insurance_dataset(num_records=args.records, num_partitions=args.partitions)
        print("      Dataset Summary:", json.dumps(gen_info))
    else:
        print("[1/4] Skipping dataset generation (--skip-gen).")

    print("[2/4] Running Big Data ETL (Dask + PyArrow Acero + Java 26 ForkJoinPool + Discretization)...")
    etl_info = run_bigdata_etl()
    print(
        "      ETL Summary:",
        json.dumps({k: v for k, v in etl_info.items() if k != "region_risk_summary"}),
    )

    print("[3/4] Mining FP-Growth Rules & Training Classification / Prediction Models...")
    train_info = run_training_pipeline(
        min_support=args.min_support,
        min_confidence=args.min_confidence,
    )
    print("      FP-Growth:", json.dumps(train_info["fp_growth"]))
    print("      Risk Classification:", json.dumps(train_info["risk_tier_classification"]))
    print("      Claim Prediction:", json.dumps(train_info["claim_prediction"]))
    print("      Add-on Prediction:", json.dumps(train_info["addon_recommendation"]))

    print("[4/4] Building Interactive HTML Dashboard...")
    dash_path = write_static_dashboard()
    print(f"      Static Dashboard saved to: {dash_path}")
    print("\nPipeline complete! Start live dashboard server with: python server.py")


if __name__ == "__main__":
    main()

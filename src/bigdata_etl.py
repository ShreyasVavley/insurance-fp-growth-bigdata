"""Big Data ETL, feature engineering, discretization, and Dask/PyArrow/Java benchmarks."""

from __future__ import annotations

import json
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import dask
import numpy as np
import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from src.config import (
    BASE_DIR,
    BENCHMARK_JSON_PATH,
    FEATURES_PARQUET_DIR,
    RAW_PARQUET_DIR,
    TRANSACTIONS_PARQUET_PATH,
    ensure_directories,
)

JAVA_SRC = BASE_DIR / "java" / "BigDataAggregator.java"
JAVA_BUILD_DIR = BASE_DIR / "java" / "build"
_FALLBACK_JAVA_EXE = Path(r"C:\Program Files\Java\jdk-26.0.2\bin\java.exe")
_FALLBACK_JAVAC_EXE = Path(r"C:\Program Files\Java\jdk-26.0.2\bin\javac.exe")


def _resolve_java_tools() -> tuple[Path | None, Path | None]:
    """Locate `java` and `javac` from PATH, falling back to the default JDK path."""
    java_path = shutil.which("java")
    javac_path = shutil.which("javac")
    java_exe = Path(java_path) if java_path else (_FALLBACK_JAVA_EXE if _FALLBACK_JAVA_EXE.exists() else None)
    javac_exe = Path(javac_path) if javac_path else (_FALLBACK_JAVAC_EXE if _FALLBACK_JAVAC_EXE.exists() else None)
    return java_exe, javac_exe


def compute_engineered_features_dict(cols: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Compute domain-specific insurance ratios and risk exposure index on columnar NumPy arrays."""
    out = dict(cols)
    annual_premium = np.asarray(cols["annual_premium"], dtype=np.float64)
    annual_income = np.asarray(cols["annual_income"], dtype=np.float64)
    past_claim_amount = np.asarray(cols["past_claim_amount"], dtype=np.float64)
    age = np.asarray(cols["age"], dtype=np.float64)
    bmi = np.asarray(cols["bmi"], dtype=np.float64)
    past_claims_count = np.asarray(cols["past_claims_count"], dtype=np.float64)
    driving_violations = np.asarray(cols["driving_violations"], dtype=np.float64)
    credit_score = np.asarray(cols["credit_score"], dtype=np.float64)

    out["claim_to_premium_ratio"] = np.round(past_claim_amount / np.maximum(annual_premium, 1.0), 4)
    out["premium_to_income_ratio"] = np.round(annual_premium / np.maximum(annual_income, 1.0), 4)
    out["risk_exposure_index"] = np.round(
        0.30 * (age / 75.0)
        + 0.25 * (bmi / 45.0)
        + 0.20 * (past_claims_count / 5.0)
        + 0.15 * (driving_violations / 5.0)
        + 0.10 * ((850.0 - credit_score) / 500.0),
        4,
    )
    return out


def _table_to_numpy_dict(table: pa.Table) -> dict[str, np.ndarray]:
    return {name: table[name].to_numpy(zero_copy_only=False) for name in table.column_names}


def discretize_columns_to_tokens(
    cols: dict[str, np.ndarray],
    include_targets: bool = True,
) -> dict[str, np.ndarray]:
    """Vectorized discretization of continuous & categorical columns into FP-Growth item tokens."""
    age = np.asarray(cols["age"], dtype=np.float64)
    income = np.asarray(cols["annual_income"], dtype=np.float64)
    credit = np.asarray(cols["credit_score"], dtype=np.float64)
    bmi = np.asarray(cols["bmi"], dtype=np.float64)
    tenure = np.asarray(cols["policy_tenure_years"], dtype=np.float64)
    claims = np.asarray(cols["past_claims_count"], dtype=np.int32)
    violations = np.asarray(cols["driving_violations"], dtype=np.int32)
    dependents = np.asarray(cols["dependents"], dtype=np.int32)
    coverage = np.asarray(cols["coverage_amount"], dtype=np.float64)
    vehicle_age = np.asarray(cols["vehicle_age"], dtype=np.int32)

    tokens: dict[str, np.ndarray] = {}
    tokens["age_band"] = np.select(
        [age <= 29, age <= 44, age <= 59],
        ["Age=Young_18_29", "Age=Adult_30_44", "Age=Middle_45_59"],
        default="Age=Senior_60+",
    )
    tokens["income_band"] = np.select(
        [income <= 40_000, income <= 80_000, income <= 140_000],
        ["Income=Low", "Income=Middle", "Income=UpperMid"],
        default="Income=High",
    )
    tokens["credit_band"] = np.select(
        [credit < 600, credit < 680, credit < 740],
        ["Credit=Poor", "Credit=Fair", "Credit=Good"],
        default="Credit=Excellent",
    )
    tokens["bmi_band"] = np.select(
        [bmi < 25.0, bmi < 30.0],
        ["BMI=Normal", "BMI=Overweight"],
        default="BMI=Obese",
    )
    tokens["tenure_band"] = np.select(
        [tenure <= 1, tenure <= 4, tenure <= 9],
        ["Tenure=New_0_1y", "Tenure=Short_2_4y", "Tenure=Mid_5_9y"],
        default="Tenure=Loyal_10y+",
    )
    tokens["claims_band"] = np.where(
        claims == 0, "PastClaims=0", np.where(claims == 1, "PastClaims=1", "PastClaims=2+")
    )
    tokens["violations_band"] = np.where(
        violations == 0, "Violations=0", np.where(violations == 1, "Violations=1", "Violations=2+")
    )
    tokens["dependents_band"] = np.where(
        dependents == 0, "Dependents=0", np.where(dependents == 1, "Dependents=1", "Dependents=2+")
    )
    tokens["coverage_band"] = np.select(
        [coverage <= 75_000, coverage <= 200_000],
        ["Coverage=Basic", "Coverage=Standard"],
        default="Coverage=High",
    )
    tokens["vehicle_age_band"] = np.where(
        vehicle_age <= 3,
        "VehicleAge=New_0_3y",
        np.where(vehicle_age <= 8, "VehicleAge=Mid_4_8y", "VehicleAge=Old_9y+"),
    )

    # Categorical prefix encoding
    tokens["marital_status"] = np.char.add("Marital=", cols["marital_status"].astype(str))
    tokens["urban_rural"] = np.char.add("Area=", cols["urban_rural"].astype(str))
    tokens["occupation_risk"] = np.char.add("OccRisk=", cols["occupation_risk"].astype(str))
    tokens["policy_type"] = np.char.add("Policy=", cols["policy_type"].astype(str))
    tokens["smoker"] = np.char.add("Smoker=", cols["smoker"].astype(str))
    tokens["pre_existing"] = np.char.add("PreCond=", cols["pre_existing_conditions"].astype(str))
    tokens["payment_freq"] = np.char.add("PayFreq=", cols["payment_frequency"].astype(str))

    if include_targets:
        if "risk_tier" in cols:
            tokens["target_risk"] = np.char.add("RiskTier=", cols["risk_tier"].astype(str))
        if "claim_status" in cols:
            claim_arr = np.asarray(cols["claim_status"], dtype=np.int32)
            tokens["target_claim"] = np.where(claim_arr == 1, "Claim=Yes", "Claim=No")
        if "recommended_addon" in cols:
            tokens["target_addon"] = np.char.add("Addon=", cols["recommended_addon"].astype(str))

    return tokens


def discretize_single_record(record: dict[str, Any]) -> list[str]:
    """Discretize one customer dictionary using the exact same vectorized rules."""
    cols = {k: np.array([v]) for k, v in record.items()}
    feat_cols = compute_engineered_features_dict(cols)
    tok_cols = discretize_columns_to_tokens(feat_cols, include_targets=False)
    return [str(tok_cols[k][0]) for k in tok_cols]


@dask.delayed
def _process_parquet_partition(part_path: str, out_features_path: str) -> dict[str, Any]:
    """Dask delayed worker: reads one Parquet shard, engineers features, writes output shard."""
    tbl = pq.read_table(part_path)
    cols = _table_to_numpy_dict(tbl)
    feat_cols = compute_engineered_features_dict(cols)
    out_tbl = pa.table({k: pa.array(v) for k, v in feat_cols.items()})
    pq.write_table(out_tbl, out_features_path, compression="snappy")

    # Compute local partial aggregation (Map step)
    regions = feat_cols["region"].astype(str)
    risks = feat_cols["risk_tier"].astype(str)
    prems = feat_cols["annual_premium"].astype(np.float64)
    claims = feat_cols["claim_status"].astype(np.float64)

    partial_stats: dict[tuple[str, str], list[float]] = {}
    for r, rk, p, c in zip(regions, risks, prems, claims):
        key = (r, rk)
        if key not in partial_stats:
            partial_stats[key] = [0.0, 0.0, 0.0]
        partial_stats[key][0] += 1.0
        partial_stats[key][1] += p
        partial_stats[key][2] += c

    return {"rows": tbl.num_rows, "partial_stats": partial_stats}


def _run_java_parallel_benchmark(table: pa.Table, tmp_csv_path: Path) -> dict[str, Any]:
    """Compile and run Java ForkJoinPool aggregator benchmark on exported CSV."""
    java_exe, javac_exe = _resolve_java_tools()
    if not JAVA_SRC.exists() or java_exe is None or javac_exe is None:
        return {"available": False, "reason": "JDK (java/javac) or Java source not found"}

    try:
        JAVA_BUILD_DIR.mkdir(parents=True, exist_ok=True)
        pacsv.write_csv(table, tmp_csv_path)

        subprocess.run(
            [str(javac_exe), "-d", str(JAVA_BUILD_DIR), str(JAVA_SRC)],
            check=True,
            capture_output=True,
            text=True,
        )
        t0 = time.perf_counter()
        proc = subprocess.run(
            [str(java_exe), "-cp", str(JAVA_BUILD_DIR), "BigDataAggregator", str(tmp_csv_path)],
            check=True,
            capture_output=True,
            text=True,
        )
        wall_sec = round(time.perf_counter() - t0, 3)
        jvm_stats = json.loads(proc.stdout.strip().splitlines()[-1])
        return {
            "available": True,
            "wall_seconds": wall_sec,
            "jvm_compute_ms": jvm_stats["elapsed_ms"],
            "records": jvm_stats["records"],
            "groups": jvm_stats["groups"],
        }
    except Exception as exc:
        return {"available": False, "reason": str(exc)}
    finally:
        if tmp_csv_path.exists():
            tmp_csv_path.unlink(missing_ok=True)


def run_bigdata_etl(
    raw_dir: Path = RAW_PARQUET_DIR,
    features_dir: Path = FEATURES_PARQUET_DIR,
    transactions_path: Path = TRANSACTIONS_PARQUET_PATH,
    benchmark_path: Path = BENCHMARK_JSON_PATH,
) -> dict[str, Any]:
    """Execute Dask parallel partitioned ETL, PyArrow Acero aggregation, discretization, and benchmarks."""
    ensure_directories()

    part_files = sorted(raw_dir.glob("*.parquet"))
    if not part_files:
        raise FileNotFoundError(f"No Parquet partitions found in {raw_dir}")

    if features_dir.exists():
        shutil.rmtree(features_dir)
    features_dir.mkdir(parents=True, exist_ok=True)

    # 1. Dask Parallel Partitioned Map-Reduce ETL
    t_dask = time.perf_counter()
    tasks = [
        _process_parquet_partition(str(pf), str(features_dir / pf.name))
        for pf in part_files
    ]
    part_results = dask.compute(*tasks)

    total_rows = sum(r["rows"] for r in part_results)
    merged_stats: dict[tuple[str, str], list[float]] = {}
    for res in part_results:
        for key, vals in res["partial_stats"].items():
            if key not in merged_stats:
                merged_stats[key] = [0.0, 0.0, 0.0]
            merged_stats[key][0] += vals[0]
            merged_stats[key][1] += vals[1]
            merged_stats[key][2] += vals[2]

    region_risk_summary = sorted(
        [
            {
                "region": region,
                "risk_tier": risk_tier,
                "policy_count": int(cnt),
                "avg_premium": round(prem_sum / cnt, 2),
                "claim_rate": round(claim_sum / cnt, 4),
            }
            for (region, risk_tier), (cnt, prem_sum, claim_sum) in merged_stats.items()
        ],
        key=lambda d: (d["region"], d["risk_tier"]),
    )
    dask_seconds = round(time.perf_counter() - t_dask, 3)

    # 2. PyArrow Dataset / Acero Columnar Aggregation Benchmark
    t_arrow = time.perf_counter()
    dataset = ds.dataset(raw_dir, format="parquet")
    full_tbl = dataset.to_table()
    _ = full_tbl.group_by(["region", "risk_tier"]).aggregate(
        [("annual_premium", "mean"), ("claim_status", "mean"), ("customer_id", "count")]
    )
    _ = compute_engineered_features_dict(_table_to_numpy_dict(full_tbl))
    pyarrow_seconds = round(time.perf_counter() - t_arrow, 3)

    # 3. Discretize full dataset into FP-Growth transaction Parquet
    t_disc = time.perf_counter()
    feat_tbl = ds.dataset(features_dir, format="parquet").to_table()
    feat_cols = _table_to_numpy_dict(feat_tbl)
    tok_cols = discretize_columns_to_tokens(feat_cols, include_targets=True)
    tok_table_dict = {"customer_id": pa.array(feat_cols["customer_id"])}
    for k, arr in tok_cols.items():
        tok_table_dict[k] = pa.array(arr)
    pq.write_table(pa.table(tok_table_dict), transactions_path, compression="snappy")
    discretize_seconds = round(time.perf_counter() - t_disc, 3)

    # 4. Java 26 ForkJoinPool Big Data Benchmark
    tmp_csv = BASE_DIR / "data" / "_tmp_java_bench.csv"
    java_bench = _run_java_parallel_benchmark(full_tbl, tmp_csv)

    benchmarks = {
        "total_records": int(total_rows),
        "parquet_partitions": len(part_files),
        "dask_parallel_etl_seconds": dask_seconds,
        "pyarrow_acero_seconds": pyarrow_seconds,
        "discretization_seconds": discretize_seconds,
        "java26_parallel_benchmark": java_bench,
        "region_risk_summary": region_risk_summary,
    }
    with open(benchmark_path, "w", encoding="utf-8") as f:
        json.dump(benchmarks, f, indent=2)

    return benchmarks


if __name__ == "__main__":
    summary = run_bigdata_etl()
    print("Big Data ETL completed:", {k: v for k, v in summary.items() if k != "region_risk_summary"})

"""Scalable synthetic insurance Big Data generator writing partitioned Apache Parquet."""

from __future__ import annotations

import shutil
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

from src.config import (
    DEFAULT_NUM_RECORDS,
    DEFAULT_PARTITIONS,
    RANDOM_SEED,
    RAW_PARQUET_DIR,
    RAW_SAMPLE_CSV,
    ensure_directories,
)

REGIONS = ["North", "South", "East", "West", "Central"]
POLICY_TYPES = ["Health", "Auto", "Life", "Home", "Travel"]
GENDERS = ["Male", "Female"]
MARITAL_STATUSES = ["Single", "Married", "Divorced"]
URBAN_RURAL = ["Urban", "Semi-Urban", "Rural"]
OCCUPATION_RISK = ["Low", "Moderate", "High"]
EDUCATION_LEVELS = ["HighSchool", "Bachelor", "Master", "PhD"]
PAYMENT_FREQS = ["Monthly", "Quarterly", "Annual"]


def _generate_chunk_table(
    chunk_size: int,
    start_id: int,
    rng: np.random.Generator,
) -> pa.Table:
    """Generate one vectorized chunk of realistic insurance policyholder records as a PyArrow Table."""
    customer_id = np.array([f"CUST_{i:07d}" for i in range(start_id, start_id + chunk_size)])
    age = rng.integers(19, 76, size=chunk_size, dtype=np.int32)
    gender = rng.choice(GENDERS, size=chunk_size, p=[0.51, 0.49])

    marital_status = np.where(
        age < 26,
        rng.choice(MARITAL_STATUSES, size=chunk_size, p=[0.78, 0.20, 0.02]),
        np.where(
            age < 50,
            rng.choice(MARITAL_STATUSES, size=chunk_size, p=[0.24, 0.66, 0.10]),
            rng.choice(MARITAL_STATUSES, size=chunk_size, p=[0.12, 0.70, 0.18]),
        ),
    )

    dependents = np.where(
        marital_status == "Married",
        rng.choice([0, 1, 2, 3, 4], size=chunk_size, p=[0.15, 0.28, 0.35, 0.16, 0.06]),
        rng.choice([0, 1, 2], size=chunk_size, p=[0.75, 0.18, 0.07]),
    ).astype(np.int32)

    region = rng.choice(REGIONS, size=chunk_size, p=[0.22, 0.23, 0.18, 0.22, 0.15])
    urban_rural = rng.choice(URBAN_RURAL, size=chunk_size, p=[0.52, 0.28, 0.20])
    education_level = rng.choice(EDUCATION_LEVELS, size=chunk_size, p=[0.24, 0.44, 0.24, 0.08])
    occupation_risk = rng.choice(OCCUPATION_RISK, size=chunk_size, p=[0.54, 0.31, 0.15])

    edu_mult = np.select(
        [
            education_level == "HighSchool",
            education_level == "Bachelor",
            education_level == "Master",
            education_level == "PhD",
        ],
        [0.80, 1.05, 1.32, 1.48],
        default=1.0,
    )
    urban_mult = np.where(urban_rural == "Urban", 1.20, np.where(urban_rural == "Semi-Urban", 1.0, 0.82))
    age_curve = 0.75 + 0.55 * np.sin(np.clip((age - 18) / 55.0, 0.05, 1.0) * np.pi)
    base_income = rng.lognormal(mean=10.65, sigma=0.45, size=chunk_size)
    annual_income = np.round(np.clip(base_income * edu_mult * urban_mult * age_curve, 18_000, 450_000), 2)

    credit_mean = 650 + 45 * np.log10(annual_income / 35_000) + 0.5 * (age - 30)
    credit_score = np.clip(np.round(rng.normal(credit_mean, 55, size=chunk_size)), 350, 850).astype(np.int32)

    bmi = np.round(np.clip(rng.normal(26.2 + 0.05 * (age - 35), 4.8, size=chunk_size), 16.5, 48.0), 1)
    smoker_prob = np.where(occupation_risk == "High", 0.29, np.where(age > 55, 0.21, 0.16))
    smoker = np.where(rng.random(chunk_size) < smoker_prob, "Yes", "No")

    pre_cond_score = (
        0.022 * np.maximum(age - 28, 0)
        + 0.25 * (smoker == "Yes")
        + 0.20 * (bmi >= 30.0)
        + rng.normal(0, 0.35, size=chunk_size)
    )
    pre_existing_conditions = np.select(
        [pre_cond_score < 0.45, pre_cond_score < 0.95],
        ["None", "Mild"],
        default="Chronic",
    )

    policy_type = rng.choice(POLICY_TYPES, size=chunk_size, p=[0.30, 0.28, 0.20, 0.14, 0.08])
    policy_tenure_years = np.clip(rng.integers(0, 18, size=chunk_size), 0, np.maximum(age - 18, 1)).astype(np.int32)
    num_active_policies = rng.choice([1, 2, 3, 4], size=chunk_size, p=[0.46, 0.32, 0.16, 0.06]).astype(np.int32)
    payment_frequency = rng.choice(PAYMENT_FREQS, size=chunk_size, p=[0.44, 0.24, 0.32])

    vehicle_age = np.where(
        policy_type == "Auto",
        rng.integers(0, 16, size=chunk_size),
        rng.integers(0, 10, size=chunk_size),
    ).astype(np.int32)
    viol_rate = np.where(
        (age < 27) & (policy_type == "Auto"),
        1.1,
        np.where(occupation_risk == "High", 0.65, 0.30),
    )
    driving_violations = np.clip(rng.poisson(viol_rate, size=chunk_size), 0, 6).astype(np.int32)

    policy_scale = np.select(
        [
            policy_type == "Life",
            policy_type == "Home",
            policy_type == "Health",
            policy_type == "Auto",
            policy_type == "Travel",
        ],
        [4.5, 3.8, 1.6, 0.85, 0.45],
        default=1.0,
    )
    coverage_amount = np.round(
        np.clip(annual_income * policy_scale * rng.uniform(0.6, 1.5, size=chunk_size), 10_000, 2_500_000),
        -2,
    )
    deductible = rng.choice([250, 500, 1000, 2000, 5000], size=chunk_size, p=[0.18, 0.32, 0.28, 0.15, 0.07]).astype(
        np.int32
    )

    latent_risk = (
        0.032 * np.maximum(age - 30, 0)
        + 1.35 * (smoker == "Yes")
        + 0.75 * (pre_existing_conditions == "Mild")
        + 1.75 * (pre_existing_conditions == "Chronic")
        + 0.55 * (bmi >= 30.0)
        + 0.48 * driving_violations
        + 0.70 * (occupation_risk == "High")
        + 0.55 * (credit_score < 600)
        - 0.08 * policy_tenure_years
        - 0.35 * (credit_score >= 740)
        + rng.normal(0, 0.55, size=chunk_size)
    )

    lam_claims = np.clip(np.exp((latent_risk - 2.2) * 0.65) * (0.4 + 0.08 * policy_tenure_years), 0.03, 5.5)
    past_claims_count = np.clip(rng.poisson(lam_claims, size=chunk_size), 0, 8).astype(np.int32)
    past_claim_amount = np.where(
        past_claims_count > 0,
        np.round(
            past_claims_count * rng.lognormal(mean=7.7, sigma=0.65, size=chunk_size) * (1 + 0.15 * (latent_risk > 2.0)),
            2,
        ),
        0.0,
    )

    risk_loading = 1.0 + 0.18 * np.maximum(latent_risk, 0) + 0.10 * past_claims_count
    deductible_disc = 1.0 - 0.04 * np.log2(deductible / 250.0)
    annual_premium = np.round(
        np.clip(
            (coverage_amount * 0.012 + 320.0) * risk_loading * deductible_disc * rng.uniform(0.9, 1.12, chunk_size),
            250.0,
            45_000.0,
        ),
        2,
    )

    total_risk_index = latent_risk + 0.55 * past_claims_count + 0.25 * (past_claim_amount > 8000)
    risk_tier = np.select(
        [total_risk_index < 1.35, total_risk_index < 3.05],
        ["Low", "Medium"],
        default="High",
    )

    claim_logit = -2.45 + 0.85 * latent_risk + 0.60 * past_claims_count - 0.10 * policy_tenure_years
    claim_prob = 1.0 / (1.0 + np.exp(-np.clip(claim_logit, -10, 10)))
    claim_status = (rng.random(chunk_size) < claim_prob).astype(np.int32)

    s_crit = 1.8 * (smoker == "Yes") + 1.6 * (pre_existing_conditions != "None") + 1.1 * (age >= 45) + 0.8 * (policy_type == "Health")
    s_auto = 2.4 * (policy_type == "Auto") + 1.1 * (driving_violations >= 1) + 0.9 * (vehicle_age <= 4)
    s_life = 2.0 * (marital_status == "Married") + 1.4 * (dependents >= 1) + 1.3 * (policy_type == "Life") + 0.6 * ((age >= 28) & (age <= 52))
    s_home = 2.5 * (policy_type == "Home") + 1.0 * (urban_rural == "Urban") + 0.7 * (coverage_amount >= 150_000)
    s_ncb = 1.9 * (past_claims_count == 0) + 1.2 * (policy_tenure_years >= 4) + 1.0 * (credit_score >= 710)

    score_matrix = np.vstack([s_crit, s_auto, s_life, s_home, s_ncb]).T
    score_matrix += rng.normal(0, 0.35, size=score_matrix.shape)
    addon_names = np.array([
        "Critical_Illness_Rider",
        "Zero_Dep_Auto_Cover",
        "Term_Life_Booster",
        "Home_Contents_Shield",
        "No_Claim_Bonus_Protector",
    ])
    recommended_addon = addon_names[np.argmax(score_matrix, axis=1)]

    return pa.table(
        {
            "customer_id": pa.array(customer_id, type=pa.string()),
            "age": pa.array(age, type=pa.int32()),
            "gender": pa.array(gender, type=pa.string()),
            "marital_status": pa.array(marital_status, type=pa.string()),
            "dependents": pa.array(dependents, type=pa.int32()),
            "region": pa.array(region, type=pa.string()),
            "urban_rural": pa.array(urban_rural, type=pa.string()),
            "education_level": pa.array(education_level, type=pa.string()),
            "occupation_risk": pa.array(occupation_risk, type=pa.string()),
            "annual_income": pa.array(annual_income, type=pa.float64()),
            "credit_score": pa.array(credit_score, type=pa.int32()),
            "bmi": pa.array(bmi, type=pa.float64()),
            "smoker": pa.array(smoker, type=pa.string()),
            "pre_existing_conditions": pa.array(pre_existing_conditions, type=pa.string()),
            "policy_type": pa.array(policy_type, type=pa.string()),
            "policy_tenure_years": pa.array(policy_tenure_years, type=pa.int32()),
            "num_active_policies": pa.array(num_active_policies, type=pa.int32()),
            "payment_frequency": pa.array(payment_frequency, type=pa.string()),
            "vehicle_age": pa.array(vehicle_age, type=pa.int32()),
            "driving_violations": pa.array(driving_violations, type=pa.int32()),
            "coverage_amount": pa.array(coverage_amount, type=pa.float64()),
            "deductible": pa.array(deductible, type=pa.int32()),
            "annual_premium": pa.array(annual_premium, type=pa.float64()),
            "past_claims_count": pa.array(past_claims_count, type=pa.int32()),
            "past_claim_amount": pa.array(past_claim_amount, type=pa.float64()),
            "risk_tier": pa.array(risk_tier, type=pa.string()),
            "claim_status": pa.array(claim_status, type=pa.int32()),
            "recommended_addon": pa.array(recommended_addon, type=pa.string()),
        }
    )


def generate_insurance_dataset(
    num_records: int = DEFAULT_NUM_RECORDS,
    num_partitions: int = DEFAULT_PARTITIONS,
    seed: int = RANDOM_SEED,
    output_dir: Path = RAW_PARQUET_DIR,
    sample_csv_path: Path = RAW_SAMPLE_CSV,
) -> dict:
    """Generate a partitioned Apache Parquet insurance dataset and a 2,000-row CSV sample."""
    ensure_directories()
    t0 = time.perf_counter()

    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    chunk_size = max(1, num_records // num_partitions)
    total_written = 0
    sample_written = False

    part_idx = 0
    while total_written < num_records:
        current_size = min(chunk_size, num_records - total_written)
        tbl = _generate_chunk_table(current_size, total_written + 1, rng)
        part_path = output_dir / f"part-{part_idx:04d}.parquet"
        pq.write_table(tbl, part_path, compression="snappy")

        if not sample_written:
            pacsv.write_csv(tbl.slice(0, min(2000, tbl.num_rows)), sample_csv_path)
            sample_written = True

        total_written += current_size
        part_idx += 1

    elapsed = round(time.perf_counter() - t0, 3)
    parquet_size_mb = round(
        sum(f.stat().st_size for f in output_dir.glob("*.parquet")) / (1024 * 1024),
        2,
    )
    return {
        "num_records": total_written,
        "num_partitions": part_idx,
        "parquet_dir": str(output_dir),
        "parquet_size_mb": parquet_size_mb,
        "generation_seconds": elapsed,
    }


if __name__ == "__main__":
    print(generate_insurance_dataset())

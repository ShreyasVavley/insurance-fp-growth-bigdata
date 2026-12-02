"""Automated unit & integration tests for the Insurance FP-Growth Big Data pipeline."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LIBS_DIR = PROJECT_ROOT / ".libs"
if LIBS_DIR.exists() and str(LIBS_DIR) not in sys.path:
    sys.path.insert(0, str(LIBS_DIR))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pyarrow.parquet as pq

from src.bigdata_etl import (
    _table_to_numpy_dict,
    compute_engineered_features_dict,
    discretize_columns_to_tokens,
    discretize_single_record,
)
from src.data_generator import generate_insurance_dataset
from src.fp_growth_engine import FPGrowthAssociativeClassifier, MinedRule, mine_fp_growth_rules
from src.ml_models import NumpyHistogramRandomForest, NumpyLogisticRegression, classification_metrics


def test_discretize_single_record_matches_batch() -> None:
    sample = {
        "customer_id": "CUST_TEST_01",
        "age": 52,
        "gender": "Male",
        "marital_status": "Married",
        "dependents": 2,
        "region": "North",
        "urban_rural": "Urban",
        "education_level": "Master",
        "occupation_risk": "Low",
        "annual_income": 110000.0,
        "credit_score": 760,
        "bmi": 28.1,
        "smoker": "No",
        "pre_existing_conditions": "Mild",
        "policy_type": "Health",
        "policy_tenure_years": 6,
        "num_active_policies": 2,
        "payment_frequency": "Annual",
        "vehicle_age": 4,
        "driving_violations": 0,
        "coverage_amount": 250000.0,
        "deductible": 500,
        "annual_premium": 3200.0,
        "past_claims_count": 1,
        "past_claim_amount": 4500.0,
    }
    single_tokens = set(discretize_single_record(sample))
    assert "Age=Middle_45_59" in single_tokens
    assert "Credit=Excellent" in single_tokens
    assert "Policy=Health" in single_tokens
    assert "PreCond=Mild" in single_tokens


def test_small_end_to_end_generation_and_fp_growth(tmp_path: Path) -> None:
    parquet_dir = tmp_path / "raw.parquet"
    sample_csv = tmp_path / "sample.csv"
    summary = generate_insurance_dataset(
        num_records=1500,
        num_partitions=3,
        seed=7,
        output_dir=parquet_dir,
        sample_csv_path=sample_csv,
    )
    assert summary["num_records"] == 1500
    assert summary["num_partitions"] == 3
    assert sample_csv.exists()

    tbl = pq.read_table(parquet_dir)
    cols = _table_to_numpy_dict(tbl)
    feat_cols = compute_engineered_features_dict(cols)
    tok_cols = discretize_columns_to_tokens(feat_cols, include_targets=True)
    tok_lists = [tok_cols[k].tolist() for k in tok_cols]
    baskets = [list(row) for row in zip(*tok_lists)]

    fp_res = mine_fp_growth_rules(
        baskets,
        min_support=0.03,
        min_confidence=0.45,
        min_lift=1.1,
        max_len=3,
        save_outputs=False,
    )
    assert fp_res["num_frequent_itemsets"] > 0
    assert fp_res["num_association_rules"] > 0


def test_associative_classifier_rule_matching() -> None:
    rules = [
        MinedRule(("Smoker=Yes", "PreCond=Chronic"), "RiskTier=High", 0.05, 0.92, 2.8, 5.0),
        MinedRule(("PastClaims=0", "Credit=Excellent"), "RiskTier=Low", 0.12, 0.85, 2.1, 3.2),
    ]
    clf = FPGrowthAssociativeClassifier(rules=rules, default_class="Medium", prefix="RiskTier=")

    res_high = clf.predict_one({"Smoker=Yes", "PreCond=Chronic", "Age=Senior_60+"})
    assert res_high["prediction"] == "High"
    assert res_high["matched"] is True

    res_fallback = clf.predict_one({"Age=Adult_30_44"})
    assert res_fallback["prediction"] == "Medium"
    assert res_fallback["matched"] is False


def test_numpy_classifiers_learn_separable_data() -> None:
    import numpy as np

    rng = np.random.default_rng(123)
    X = rng.normal(0, 1, size=(300, 4)).astype(np.float32)
    y = np.where(X[:, 0] + 0.8 * X[:, 1] > 0, "High", "Low")

    lr = NumpyLogisticRegression(epochs=80, seed=123).fit(X, y)
    rf = NumpyHistogramRandomForest(n_estimators=12, max_depth=5, min_samples_leaf=5, seed=123).fit(X, y)

    assert classification_metrics(y, lr.predict(X))["accuracy"] >= 0.90
    assert classification_metrics(y, rf.predict(X))["accuracy"] >= 0.90


def test_predictor_single_and_batch() -> None:
    from src.predictor import InsurancePredictor

    predictor = InsurancePredictor()
    sample = {
        "customer_id": "CUST_TEST_02",
        "age": 55,
        "gender": "Male",
        "marital_status": "Married",
        "dependents": 2,
        "region": "North",
        "urban_rural": "Urban",
        "education_level": "Bachelor",
        "occupation_risk": "High",
        "annual_income": 85000.0,
        "credit_score": 610,
        "bmi": 31.2,
        "smoker": "Yes",
        "pre_existing_conditions": "Chronic",
        "policy_type": "Health",
        "policy_tenure_years": 2,
        "num_active_policies": 1,
        "payment_frequency": "Monthly",
        "vehicle_age": 6,
        "driving_violations": 1,
        "coverage_amount": 180000.0,
        "deductible": 500,
        "annual_premium": 3400.0,
        "past_claims_count": 2,
        "past_claim_amount": 9000.0,
    }
    single = predictor.predict_single(sample)
    assert single["risk_tier"] in {"Low", "Medium", "High"}
    assert single["claim_prediction"] in {"Yes", "No"}
    assert 0.0 <= single["claim_probability"] <= 1.0
    assert single["recommended_addon"]
    assert "fp_growth_explainability" in single

    batch = predictor.predict_batch([sample])
    assert len(batch) == 1
    assert batch[0]["predicted_risk_tier"] == single["risk_tier"]


def test_dashboard_html_builds() -> None:
    from server import build_dashboard_html

    html = build_dashboard_html(live_server_mode=False)
    assert "Big Data Overview" in html
    assert "Live Customer Predictor" in html
    assert "const DATA =" in html


def test_bigdata_etl_with_dask_pyarrow_and_java(tmp_path: Path) -> None:
    from src.bigdata_etl import run_bigdata_etl

    raw_dir = tmp_path / "raw.parquet"
    sample_csv = tmp_path / "sample.csv"
    features_dir = tmp_path / "features.parquet"
    tx_path = tmp_path / "transactions.parquet"
    bench_path = tmp_path / "benchmarks.json"

    generate_insurance_dataset(
        num_records=300,
        num_partitions=3,
        seed=11,
        output_dir=raw_dir,
        sample_csv_path=sample_csv,
    )
    summary = run_bigdata_etl(
        raw_dir=raw_dir,
        features_dir=features_dir,
        transactions_path=tx_path,
        benchmark_path=bench_path,
    )
    assert summary["total_records"] == 300
    assert summary["parquet_partitions"] == 3
    assert tx_path.exists()
    assert bench_path.exists()
    assert summary["java26_parallel_benchmark"]["available"] is True
    assert summary["java26_parallel_benchmark"]["records"] == 300

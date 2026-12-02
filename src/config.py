"""Central configuration for the Insurance FP-Growth & Big Data pipeline."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

RAW_PARQUET_DIR = RAW_DATA_DIR / "insurance_records.parquet"
RAW_SAMPLE_CSV = RAW_DATA_DIR / "insurance_sample.csv"
FEATURES_PARQUET_DIR = PROCESSED_DATA_DIR / "features.parquet"
TRANSACTIONS_PARQUET_PATH = PROCESSED_DATA_DIR / "transactions.parquet"

FREQUENT_ITEMSETS_PATH = REPORTS_DIR / "frequent_itemsets.csv"
ASSOCIATION_RULES_PATH = REPORTS_DIR / "association_rules.csv"
CLASS_RULES_RISK_PATH = REPORTS_DIR / "class_rules_risk.csv"
CLASS_RULES_CLAIM_PATH = REPORTS_DIR / "class_rules_claim.csv"
ADDON_RULES_PATH = REPORTS_DIR / "addon_recommendation_rules.csv"
METRICS_JSON_PATH = REPORTS_DIR / "metrics.json"
BENCHMARK_JSON_PATH = REPORTS_DIR / "bigdata_benchmarks.json"

DEFAULT_NUM_RECORDS = 120_000
DEFAULT_PARTITIONS = 8
RANDOM_SEED = 42

# FP-Growth hyper-parameters
MIN_SUPPORT = 0.03
MIN_CONFIDENCE = 0.45
MIN_LIFT = 1.15
MAX_ITEMSET_LEN = 3
TOP_PATTERN_FEATURES = 24

NUMERIC_FEATURES = [
    "age",
    "annual_income",
    "credit_score",
    "bmi",
    "dependents",
    "policy_tenure_years",
    "coverage_amount",
    "annual_premium",
    "deductible",
    "num_active_policies",
    "vehicle_age",
    "driving_violations",
    "past_claims_count",
    "past_claim_amount",
    "claim_to_premium_ratio",
    "premium_to_income_ratio",
    "risk_exposure_index",
]

CATEGORICAL_FEATURES = [
    "gender",
    "marital_status",
    "region",
    "urban_rural",
    "occupation_risk",
    "education_level",
    "policy_type",
    "payment_frequency",
    "smoker",
    "pre_existing_conditions",
]

TARGET_RISK = "risk_tier"
TARGET_CLAIM = "claim_status"
TARGET_ADDON = "recommended_addon"

RISK_TIERS = ["Low", "Medium", "High"]
ADDON_CLASSES = [
    "Critical_Illness_Rider",
    "Zero_Dep_Auto_Cover",
    "Term_Life_Booster",
    "Home_Contents_Shield",
    "No_Claim_Bonus_Protector",
]


def ensure_directories() -> None:
    """Create all project output directories if they do not exist."""
    for directory in (
        DATA_DIR,
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        MODELS_DIR,
        REPORTS_DIR,
        FIGURES_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)

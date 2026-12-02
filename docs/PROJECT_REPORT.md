# Mini-Project Report: Insurance Classification and Prediction using the FP-Growth Algorithm and Big Data Tools

## 1. Abstract
Insurance underwriting, claim forecasting, and policy cross-selling require analyzing high-volume, multi-dimensional policyholder records spanning demographics, credit history, health indicators, and historical claims. Traditional association mining algorithms such as Apriori suffer from exponential candidate generation and repeated full-dataset scans, making them unsuitable for large-scale insurance datasets.

This project designs and implements an end-to-end **Big Data Analytics and Associative Classification pipeline** combining **Apache Parquet partitioned storage**, **Dask parallel DAG execution**, **Apache PyArrow Acero columnar aggregation**, a **Java 26 `ForkJoinPool` parallel JVM worker**, and an exact **FP-Growth (Frequent Pattern Growth)** engine (`FPNode` / `FPTree`). Using **120,000 synthetic insurance policyholder records** across **8 Snappy-compressed Parquet partitions**, the system mines frequent behavioral patterns and Class Association Rules (CARs), builds an interpretable **CBA-style FP-Growth Associative Classifier**, and integrates top mined pattern meta-features into **Hybrid Machine Learning models** (`FP-Growth + HistRF` and `FP-Growth + LogisticRegression`) for three tasks:
1. **Risk Tier Classification** (`Low`, `Medium`, `High`)
2. **Claim Likelihood Prediction** (`Claim=Yes` / `Claim=No`)
3. **Add-on Cross-Sell Recommendation** (5 insurance riders)

---

## 2. Objectives
- Store and process high-volume insurance policy records using partitioned columnar **Apache Parquet** and parallel **Big Data engines** (**Dask**, **PyArrow Acero**, **Java 26 Parallel Streams**, plus a **PySpark MLlib** companion pipeline).
- Discretize continuous actuarial and behavioral attributes into semantic transaction baskets without test-set leakage.
- Implement the **FP-Growth algorithm** (`FPTree` + conditional pattern bases) to discover high-confidence, high-lift insurance rules without candidate generation.
- Compare **Pure FP-Growth Associative Classification**, **Baseline ML Classifiers**, and **FP-Growth Hybrid Classifiers** using Accuracy, Weighted F1-Score, ROC-AUC, Confusion Matrix, and Feature Importance.
- Deliver an interactive **5-tab Web Dashboard** (`server.py` / `reports/dashboard.html`) with live explainable customer scoring showing the exact FP-Growth rules triggered.

---

## 3. System Architecture & Pipeline Workflow

```text
  [120,000 Insurance Records]
               │
               ▼  (8 Snappy Parquet Partitions)
  ┌─────────────────────────────────────────────────────────┐
  │  Big Data ETL & Benchmarking Layer                      │
  │  • Dask delayed parallel partition Map-Reduce (0.259s)  │
  │  • PyArrow Dataset + Acero columnar engine (0.071s)     │
  │  • Java 26 ForkJoinPool JVM worker (0.351s / 255 ms)    │
  └─────────────────────────────────────────────────────────┘
               │
               ├──► Continuous & Categorical Feature Matrix
               │
               └──► Discretized Semantic Token Baskets
                             │
                             ▼  (96,002 Training Split)
  ┌─────────────────────────────────────────────────────────┐
  │  FP-Tree & FP-Growth Engine                             │
  │  • Compressed Prefix Tree + Conditional FP-Trees        │
  │  • 14,752 Frequent Itemsets | 4,158 Association Rules   │
  │  • Top-24 Pattern Indicators + 4 Aggregate Class Scores │
  └─────────────────────────────────────────────────────────┘
               │
               ├──► Pure FP-Growth Associative Classifier
               │
               └──► Hybrid Feature Matrix (Base + FP-Growth)
                             │
                             ▼
  ┌─────────────────────────────────────────────────────────┐
  │  Classification & Prediction Evaluation + Web UI        │
  │  • Risk Tier (84.65% HistRF / 87.24% LogisticReg)       │
  │  • Claim Prediction (0.8610 ROC-AUC)                    │
  │  • Add-on Cross-Sell (83.82% Accuracy)                  │
  └─────────────────────────────────────────────────────────┘
```

---

## 4. Dataset & Feature Discretization
- **Scale:** `120,000` records (`96,002` train / `23,998` stratified test), `28` columns stored across `8` Snappy-compressed `.parquet` shards (`data/raw/insurance_records.parquet`).
- **Class Distribution:** `Low` (`58,383`), `Medium` (`33,824`), `High` (`27,793`); overall historical claim rate `25.47%`.
- **Engineered Ratios:** `claim_to_premium_ratio`, `premium_to_income_ratio`, and `risk_exposure_index`.
- **Semantic Discretization for FP-Growth:** Numeric attributes are binned into interpretable tokens (`Age=Young_18_29`, `Age=Adult_30_44`, `Age=Middle_45_59`, `Age=Senior_60+`, `Credit=Poor..Excellent`, `BMI=Normal..Obese`, `PastClaims=0/1/2+`, `Tenure=New_0_1y..Loyal_10y+`, etc.) producing `66` unique items.

---

## 5. Big Data Engine Benchmarks
| Processing Engine | Operation | Execution Time |
| :--- | :--- | :---: |
| **Apache PyArrow Acero** | Full Parquet dataset scan, `region × risk_tier` aggregation & vector engineering | **0.071s** |
| **Dask (`dask.delayed`)** | Parallel partition-by-partition ETL & Map-Reduce aggregation (8 shards) | **0.259s** |
| **Java 26 (`ForkJoinPool`)** | Parallel JVM stream grouping across 120,000 CSV records (`BigDataAggregator.java`) | **0.351s** (`255 ms` JVM) |
| **Vectorized Discretization** | Semantic basket generation + Parquet export | **0.482s** |

*(A companion Apache Spark MLlib script using `pyspark.ml.fpm.FPGrowth` and `RandomForestClassifier` is also included in [pyspark_pipeline.py](../pyspark_pipeline.py) for Spark/Colab cluster execution.)*

---

## 6. FP-Growth Mining Results & Top Rules
Running FP-Growth (`min_support=0.03`, `min_confidence=0.45`, `min_lift=1.15`, `max_len=3`) on the `96,002` training transactions (`94,886` compressed unique weighted baskets) produced:
- **14,752** Frequent Itemsets
- **4,158** Association Rules (**437** Risk Tier rules, **234** Claim rules, **351** Add-on rules)

### Sample High-Lift Class Association Rules
| Category | Antecedents | Consequent | Support | Confidence | Lift |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **Risk Tier** | `PastClaims=2+, PreCond=Chronic` | `RiskTier=High` | 0.1099 | **0.9580** | **4.14** |
| **Risk Tier** | `PreCond=Chronic, Smoker=Yes` | `RiskTier=High` | 0.0670 | **0.9450** | **4.08** |
| **Risk Tier** | `PastClaims=0, PreCond=None` | `RiskTier=Low` | 0.2989 | **0.8987** | **1.85** |
| **Claim** | `PastClaims=0, Tenure=Loyal_10y+` | `Claim=No` | 0.1720 | **0.9550** | **1.28** |
| **Add-on** | `Dependents=2+, Policy=Life` | `Addon=Term_Life_Booster` | 0.0717 | **0.9308** | **2.36** |
| **Add-on** | `Age=Senior_60+, Smoker=Yes` | `Addon=Critical_Illness_Rider` | 0.0535 | **0.8669** | **3.85** |

---

## 7. Model Evaluation Results (23,998 Test Records)

### 7.1 Risk Tier Classification (`Low`, `Medium`, `High`)
| Model | Accuracy | Precision | Recall | Weighted F1 | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **FP-Growth Rules (Pure Associative)** | 69.77% | 68.42% | 69.77% | 61.41% | 100% rule coverage; human-readable |
| **Baseline HistRF** | 84.13% | 84.10% | 84.13% | 84.07% | Raw + engineered features only |
| **FP-Growth + HistRF (Hybrid)** | **84.65%** | **84.80%** | **84.65%** | **84.69%** | +0.62% F1 gain from FP-Growth patterns |
| **Baseline LogisticReg** | **87.24%** | 87.20% | 87.24% | **87.20%** | Strong linear risk boundary |
| **FP-Growth + LogisticReg (Hybrid)** | 87.14% | 87.14% | 87.14% | 87.12% | Combines linear + rule meta-features |

### 7.2 Claim Likelihood Prediction (`Claim=Yes` / `Claim=No`)
| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **FP-Growth Rules (Pure Associative)** | 80.13% | 62.75% | 53.37% | 57.69% | — *(98.18% cov.)* |
| **Baseline HistRF** | **83.59%** | **77.12%** | **50.21%** | **60.82%** | 0.8599 |
| **FP-Growth + HistRF (Hybrid)** | 83.44% | 76.83% | 49.73% | 60.38% | **0.8610** |

### 7.3 Add-on Cross-Sell Recommendation (5 Riders)
| Model | Accuracy | Precision | Recall | Weighted F1 |
| :--- | :---: | :---: | :---: | :---: |
| **FP-Growth Rules (Pure Associative)** | 68.03% | 70.07% | 68.03% | 64.88% |
| **FP-Growth + HistRF (Hybrid)** | **83.82%** | **83.84%** | **83.82%** | **83.64%** |

### 7.4 Top Hybrid Predictors & Visual Diagnostics
In the Hybrid Random Forest (`FP-Growth + HistRF`), FP-Growth aggregate rule scores and pattern detectors ranked among the highest-importance features overall: `fp_agg_risk_high` (`0.199`), `fp_agg_risk_low` (`0.110`), and `fp_pat_16` (`0.075`) alongside `risk_exposure_index` (`0.201`).

- Model Comparison: [model_comparison.png](../reports/figures/model_comparison.png)
- Confusion Matrix: [confusion_matrix_risk.png](../reports/figures/confusion_matrix_risk.png)
- ROC Curve: [roc_curve_claims.png](../reports/figures/roc_curve_claims.png)
- Feature Importance: [feature_importance.png](../reports/figures/feature_importance.png)
- FP-Growth Rule Scatter: [top_fp_rules_scatter.png](../reports/figures/top_fp_rules_scatter.png)

---

## 8. Conclusion & Future Scope
This project demonstrates that **FP-Growth** provides transparent, auditable underwriting rules (`{PastClaims=2+, PreCond=Chronic} => RiskTier=High`, `95.8%` confidence) while **Big Data columnar storage (Parquet/PyArrow)** and **parallel execution (Dask + Java 26)** process 120,000 records in sub-second ETL time. Integrating FP-Growth meta-features into tree-based classifiers improves both Risk Tier F1 (`84.07%` → `84.69%`) and Claim ROC-AUC (`0.8599` → `0.8610`), while enabling explainable live scoring in the web dashboard.

**Future Enhancements:**
1. Deploy `pyspark_pipeline.py` on a multi-node Hadoop YARN / Spark cluster with HDFS or S3 Parquet storage.
2. Add real-time Kafka streaming ingestion for live policy quotes and claim fraud scoring.
3. Incorporate cost-sensitive thresholds and SHAP values alongside FP-Growth rule explanations.

---

## 9. Viva / Defense Quick Q&A
1. **Why use FP-Growth instead of Apriori?**
   Apriori generates exponential candidate itemsets and scans the dataset at every level $k$. FP-Growth builds a compressed prefix tree (**FP-Tree**) in just two passes and mines conditional pattern bases recursively without candidate generation.
2. **How can an association-rule algorithm perform classification?**
   By mining **Class Association Rules (CARs)** where antecedents are discretized customer attributes and consequents are target class labels (`RiskTier=...`, `Claim=...`), ranking them by Confidence and Lift (CBA approach), and also feeding top rule indicators as meta-features into ML classifiers.
3. **Why use Apache Parquet instead of CSV?**
   Parquet is a binary columnar format with Snappy compression, schema metadata, and predicate pushdown—reading only required columns and partitions dramatically faster than row-wise CSV.
4. **How did you prevent data leakage?**
   The dataset is split 80/20 stratified before FP-Growth mining; all frequent itemsets, rules, and pattern meta-features are mined exclusively from the `96,002`-record training split.

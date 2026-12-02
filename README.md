# Insurance Classification & Prediction using FP-Growth Algorithm and Big Data Tools

A complete end-to-end Data Mining & Big Data Analytics mini-project demonstrating how **FP-Growth (Frequent Pattern Growth)** association rule mining integrates with **Big Data processing tools (Apache Parquet + PyArrow Acero + Dask Parallel DAG + Java 26 ForkJoinPool)** and **Machine Learning classifiers** to solve three real-world insurance problems:

1. **Risk Tier Classification** (`Low`, `Medium`, `High`)
2. **Claim Likelihood Prediction** (`Claim=Yes` / `Claim=No` with probability & ROC-AUC)
3. **Cross-Sell Add-on Recommendation** (`Critical_Illness_Rider`, `Zero_Dep_Auto_Cover`, `Term_Life_Booster`, `Home_Contents_Shield`, `No_Claim_Bonus_Protector`)

---

## System Architecture

```text
+-------------------------------------------------------------------------+
| 1. Big Data Generation & Partitioned Storage (src/data_generator.py)    |
|    • 120,000+ policyholder records across 8 Snappy-compressed Apache    |
|      Parquet partitions (data/raw/insurance_records.parquet)            |
+-------------------------------------------------------------------------+
                                    │
                                    ▼
+-------------------------------------------------------------------------+
| 2. Distributed Big Data ETL & Benchmarks (src/bigdata_etl.py + java/)   |
|    • Dask delayed parallel Map-Reduce across Parquet partitions         |
|    • Apache PyArrow Dataset & Acero C++ columnar aggregation            |
|    • Java 26 ForkJoinPool parallel stream JVM aggregator benchmark      |
|    • Semantic discretization into transaction baskets for FP-Growth       |
+-------------------------------------------------------------------------+
                                    │
                                    ▼
+-------------------------------------------------------------------------+
| 3. FP-Tree & FP-Growth Mining (src/fp_growth_engine.py)                 |
|    • Compressed FP-Tree prefix structure + conditional pattern bases    |
|    • Class Association Rules (CARs) for RiskTier, Claim, and Add-ons    |
|    • CBA-style FP-Growth Associative Classifier                         |
|    • Top-K Pattern Meta-Feature extraction for Hybrid ML                |
+-------------------------------------------------------------------------+
                                    │
                                    ▼
+-------------------------------------------------------------------------+
| 4. Baseline vs FP-Growth Hybrid Classifiers (src/classification_models) |
|    • Pure FP-Growth Rules vs LogisticRegression / HistRandomForest vs   |
|      FP-Growth + HistRandomForest Hybrid (in vectorized NumPy)          |
|    • Outputs metrics JSON, confusion matrix, ROC & importance PNGs      |
+-------------------------------------------------------------------------+
                                    │
                                    ▼
+-------------------------------------------------------------------------+
| 5. Interactive Dashboard & Live Predictor (server.py + dashboard.html)  |
|    • 5-tab Web UI: Big Data Overview, FP-Growth Rule Explorer, Model    |
|      Evaluation, Live Customer Predictor (with Triggered Rules), Batch  |
+-------------------------------------------------------------------------+
```

---

## Project Structure

```text
insurance-fp-growth-bigdata/
├── main.py                       # End-to-end CLI pipeline runner
├── server.py                     # Live interactive Web Dashboard (HTTP + REST API)
├── app.py                        # Convenience launcher for server.py
├── requirements.txt              # Project dependencies
├── README.md                     # Documentation
├── java/
│   └── BigDataAggregator.java    # Java 26 ForkJoinPool parallel stream aggregator
├── src/
│   ├── config.py                 # Paths, feature lists, FP-Growth hyperparameters
│   ├── data_generator.py         # Partitioned Parquet insurance dataset generator
│   ├── bigdata_etl.py            # Dask + PyArrow + Java 26 ETL & benchmarks
│   ├── fp_growth_engine.py       # FP-Tree, FP-Growth & Associative Classifier
│   ├── ml_models.py              # Vectorized NumPy LogisticReg, HistRF & metrics
│   ├── classification_models.py  # Baseline, Associative & Hybrid ML evaluation
│   └── predictor.py              # Unified live & batch inference with rule tracing
├── tests/
│   └── test_pipeline.py          # Pytest unit & integration tests
├── data/                         # Generated raw & processed Parquet datasets
├── models/                       # Saved preprocessor, pattern specs & trained models
└── reports/                      # Mined FP-Growth CSVs, metrics JSON, PNGs & dashboard.html
```

---

## Quick Start

### 0. Install Dependencies
```powershell
pip install -r requirements.txt
```

### 1. Run the End-to-End Pipeline
```powershell
python main.py --records 120000 --partitions 8
```

### 2. Launch the Live Interactive Dashboard
```powershell
python server.py
```
Then open `http://127.0.0.1:8050` in your browser (or open `reports/dashboard.html` directly for the standalone interactive report).

### 3. Run Automated Tests
```powershell
python -m pytest -v
```

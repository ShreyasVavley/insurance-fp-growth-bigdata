"""Insurance classification & prediction models: FP-Growth Associative vs Baseline ML vs Hybrid."""

from __future__ import annotations

import json
import os
import pickle
import time
from typing import Any

import numpy as np
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from src.config import (
    ADDON_CLASSES,
    ADDON_RULES_PATH,
    CATEGORICAL_FEATURES,
    CLASS_RULES_CLAIM_PATH,
    CLASS_RULES_RISK_PATH,
    FEATURES_PARQUET_DIR,
    FIGURES_DIR,
    METRICS_JSON_PATH,
    MODELS_DIR,
    NUMERIC_FEATURES,
    RANDOM_SEED,
    RISK_TIERS,
    TARGET_ADDON,
    TARGET_CLAIM,
    TARGET_RISK,
    TRANSACTIONS_PARQUET_PATH,
    ensure_directories,
)
from src.fp_growth_engine import (
    FPGrowthAssociativeClassifier,
    build_pattern_feature_specs,
    mine_fp_growth_rules,
    transform_tokens_with_fp_patterns,
)
from src.ml_models import (
    NumpyHistogramRandomForest,
    NumpyLogisticRegression,
    TabularPreprocessor,
    classification_metrics,
    confusion_matrix_np,
    roc_curve_and_auc,
)


def _stratified_split(labels: np.ndarray, test_size: float = 0.20, seed: int = RANDOM_SEED) -> tuple[np.ndarray, np.ndarray]:
    """Stratified train/test index split purely in NumPy."""
    rng = np.random.default_rng(seed)
    train_parts: list[np.ndarray] = []
    test_parts: list[np.ndarray] = []
    for cls in np.unique(labels):
        cls_idx = np.where(labels == cls)[0]
        rng.shuffle(cls_idx)
        n_test = max(1, int(len(cls_idx) * test_size))
        test_parts.append(cls_idx[:n_test])
        train_parts.append(cls_idx[n_test:])
    train_idx = np.concatenate(train_parts)
    test_idx = np.concatenate(test_parts)
    rng.shuffle(train_idx)
    rng.shuffle(test_idx)
    return train_idx, test_idx


def _save_visualizations(
    risk_results: dict[str, Any],
    y_risk_test: np.ndarray,
    y_risk_pred: np.ndarray,
    claim_roc_curves: dict[str, tuple[np.ndarray, np.ndarray, float]],
    feature_names: list[str],
    importances: np.ndarray,
    all_rules: list[dict[str, Any]],
) -> None:
    """Generate evaluation and FP-Growth analysis charts into reports/figures."""
    mpl_cache = FIGURES_DIR / ".mpl_cache"
    mpl_cache.mkdir(parents=True, exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(mpl_cache)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["axes.edgecolor"] = "#cbd5e1"
    plt.rcParams["axes.grid"] = True
    plt.rcParams["grid.alpha"] = 0.3

    # 1. Model Comparison Bar Chart (Risk Tier)
    models = list(risk_results.keys())
    accs = [risk_results[m]["accuracy"] for m in models]
    f1s = [risk_results[m]["f1_weighted"] for m in models]

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(models))
    width = 0.36
    ax.bar(x - width / 2, accs, width, label="Accuracy", color="#2563eb")
    ax.bar(x + width / 2, f1s, width, label="Weighted F1", color="#0d9488")
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=16, ha="right")
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score")
    ax.set_title("Insurance Risk Tier Classification: FP-Growth vs Baseline vs Hybrid")
    ax.legend()
    for i, (a, f) in enumerate(zip(accs, f1s)):
        ax.text(i - width / 2, a + 0.015, f"{a:.1%}", ha="center", fontsize=8.5)
        ax.text(i + width / 2, f + 0.015, f"{f:.1%}", ha="center", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "model_comparison.png", dpi=160)
    plt.close(fig)

    # 2. Confusion Matrix (Risk Tier Hybrid)
    cm = confusion_matrix_np(y_risk_test, y_risk_pred, labels=RISK_TIERS)
    fig, ax = plt.subplots(figsize=(6.2, 5.0))
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax)
    ax.set_xticks(np.arange(len(RISK_TIERS)))
    ax.set_yticks(np.arange(len(RISK_TIERS)))
    ax.set_xticklabels(RISK_TIERS)
    ax.set_yticklabels(RISK_TIERS)
    ax.set_xlabel("Predicted Risk Tier")
    ax.set_ylabel("Actual Risk Tier")
    ax.set_title("Confusion Matrix: FP-Growth Hybrid Risk Classifier")
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                f"{cm[i, j]:,}",
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontweight="bold",
            )
    ax.grid(False)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "confusion_matrix_risk.png", dpi=160)
    plt.close(fig)

    # 3. ROC Curve (Claim Prediction)
    fig, ax = plt.subplots(figsize=(7, 5.0))
    for label, (fpr, tpr, auc_val) in claim_roc_curves.items():
        ax.plot(fpr, tpr, linewidth=2.2, label=f"{label} (AUC = {auc_val:.4f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Random Baseline")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Claim Likelihood Prediction ROC Curve")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "roc_curve_claims.png", dpi=160)
    plt.close(fig)

    # 4. Feature Importance (Top 15 including FP-Growth pattern features)
    top_idx = np.argsort(importances)[-15:]
    top_names = [feature_names[i] for i in top_idx]
    top_vals = importances[top_idx]
    colors = ["#f59e0b" if name.startswith("fp_") else "#3b82f6" for name in top_names]

    fig, ax = plt.subplots(figsize=(9, 5.8))
    ax.barh(top_names, top_vals, color=colors)
    ax.set_xlabel("Relative Importance (Gini Gain)")
    ax.set_title("Top 15 Predictors (Blue = Base Features, Amber = FP-Growth Patterns)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "feature_importance.png", dpi=160)
    plt.close(fig)

    # 5. FP-Growth Rules Support vs Confidence Scatter
    if all_rules:
        sample_rules = all_rules[:350]
        sup = np.array([r["support"] for r in sample_rules])
        conf = np.array([r["confidence"] for r in sample_rules])
        lift = np.array([r["lift"] for r in sample_rules])

        fig, ax = plt.subplots(figsize=(8, 5.0))
        scatter = ax.scatter(
            sup,
            conf,
            c=lift,
            s=np.clip(lift * 28, 25, 220),
            cmap="viridis",
            alpha=0.78,
            edgecolors="black",
            linewidths=0.4,
        )
        cbar = fig.colorbar(scatter, ax=ax)
        cbar.set_label("Lift")
        ax.set_xlabel("Support")
        ax.set_ylabel("Confidence")
        ax.set_title("FP-Growth Association Rules: Support vs Confidence (colored by Lift)")
        fig.tight_layout()
        fig.savefig(FIGURES_DIR / "top_fp_rules_scatter.png", dpi=160)
        plt.close(fig)


def _save_pickle(obj: Any, path: Any) -> None:
    with open(path, "wb") as f:
        pickle.dump(obj, f)


def run_training_pipeline(
    min_support: float = 0.03,
    min_confidence: float = 0.45,
) -> dict[str, Any]:
    """Train and evaluate FP-Growth, Baseline ML, and Hybrid models with leak-free train/test split."""
    ensure_directories()
    t_start = time.perf_counter()

    feat_tbl = ds.dataset(FEATURES_PARQUET_DIR, format="parquet").to_table()
    tx_tbl = pq.read_table(TRANSACTIONS_PARQUET_PATH)

    # Sort both tables by customer_id via PyArrow sort_indices so splits match row-for-row
    feat_order = feat_tbl.sort_by("customer_id")
    tx_order = tx_tbl.sort_by("customer_id")

    feat_cols = {name: feat_order[name].to_numpy(zero_copy_only=False) for name in feat_order.column_names}
    tx_feature_cols = [
        c for c in tx_order.column_names if c not in ("customer_id", "target_risk", "target_claim", "target_addon")
    ]
    tx_all_cols = [c for c in tx_order.column_names if c != "customer_id"]

    tx_all_lists = [tx_order[c].to_pylist() for c in tx_all_cols]
    all_baskets_with_targets = [list(row) for row in zip(*tx_all_lists)]

    tx_feat_lists = [tx_order[c].to_pylist() for c in tx_feature_cols]
    all_token_sets = [set(row) for row in zip(*tx_feat_lists)]

    risk_all = feat_cols[TARGET_RISK].astype(str)
    train_idx, test_idx = _stratified_split(risk_all, test_size=0.20, seed=RANDOM_SEED)

    # 1. Run FP-Growth strictly on training split
    train_baskets = [all_baskets_with_targets[i] for i in train_idx]
    fp_summary = mine_fp_growth_rules(
        train_baskets,
        min_support=min_support,
        min_confidence=min_confidence,
    )
    pattern_specs = build_pattern_feature_specs()

    train_tokens = [all_token_sets[i] for i in train_idx]
    test_tokens = [all_token_sets[i] for i in test_idx]

    fp_train_mat, fp_names = transform_tokens_with_fp_patterns(train_tokens, pattern_specs)
    fp_test_mat, _ = transform_tokens_with_fp_patterns(test_tokens, pattern_specs)

    # 2. Preprocess base tabular features
    preprocessor = TabularPreprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)
    X_train_base = preprocessor.fit_transform(feat_cols, train_idx)
    X_test_base = preprocessor.transform(feat_cols, test_idx)
    _save_pickle(preprocessor, MODELS_DIR / "preprocessor.pkl")

    hybrid_feature_names = preprocessor.feature_names_ + fp_names
    X_train_hybrid = np.hstack([X_train_base, fp_train_mat])
    X_test_hybrid = np.hstack([X_test_base, fp_test_mat])

    # =========================================================
    # TASK A: Risk Tier Classification (Low, Medium, High)
    # =========================================================
    y_risk_train = risk_all[train_idx]
    y_risk_test = risk_all[test_idx]
    vals, counts = np.unique(y_risk_train, return_counts=True)
    majority_risk = str(vals[np.argmax(counts)])

    fp_risk_clf = FPGrowthAssociativeClassifier.from_csv(
        CLASS_RULES_RISK_PATH,
        default_class=majority_risk,
        prefix="RiskTier=",
    )
    fp_risk_preds, fp_risk_cov = fp_risk_clf.predict_batch(test_tokens)
    risk_results: dict[str, Any] = {
        "FP-Growth Rules": {
            **classification_metrics(y_risk_test, np.array(fp_risk_preds)),
            "rule_coverage": fp_risk_cov,
        }
    }

    lr_base = NumpyLogisticRegression(lr=0.06, epochs=100, seed=RANDOM_SEED)
    lr_base.fit(X_train_base, y_risk_train)
    risk_results["Baseline LogisticReg"] = classification_metrics(y_risk_test, lr_base.predict(X_test_base))

    rf_base = NumpyHistogramRandomForest(n_estimators=28, max_depth=9, seed=RANDOM_SEED)
    rf_base.fit(X_train_base, y_risk_train)
    risk_results["Baseline HistRF"] = classification_metrics(y_risk_test, rf_base.predict(X_test_base))

    lr_hybrid = NumpyLogisticRegression(lr=0.06, epochs=110, seed=RANDOM_SEED)
    lr_hybrid.fit(X_train_hybrid, y_risk_train)
    risk_results["FP-Growth + LogisticReg (Hybrid)"] = classification_metrics(
        y_risk_test, lr_hybrid.predict(X_test_hybrid)
    )

    rf_hybrid = NumpyHistogramRandomForest(n_estimators=36, max_depth=10, seed=RANDOM_SEED)
    rf_hybrid.fit(X_train_hybrid, y_risk_train)
    rf_hybrid_pred = rf_hybrid.predict(X_test_hybrid)
    risk_results["FP-Growth + HistRF (Hybrid)"] = classification_metrics(y_risk_test, rf_hybrid_pred)

    _save_pickle(rf_hybrid, MODELS_DIR / "risk_hybrid_model.pkl")

    # =========================================================
    # TASK B: Claim Likelihood Prediction (0 / 1)
    # =========================================================
    y_claim_all = feat_cols[TARGET_CLAIM].astype(np.int32)
    y_claim_train = y_claim_all[train_idx]
    y_claim_test = y_claim_all[test_idx]

    majority_claim = "Yes" if np.mean(y_claim_train) >= 0.5 else "No"
    fp_claim_clf = FPGrowthAssociativeClassifier.from_csv(
        CLASS_RULES_CLAIM_PATH,
        default_class=majority_claim,
        prefix="Claim=",
    )
    fp_claim_str_preds, fp_claim_cov = fp_claim_clf.predict_batch(test_tokens)
    fp_claim_preds = np.array([1 if p == "Yes" else 0 for p in fp_claim_str_preds], dtype=np.int32)

    claim_results: dict[str, Any] = {
        "FP-Growth Rules": {
            **classification_metrics(y_claim_test, fp_claim_preds, average="binary"),
            "rule_coverage": fp_claim_cov,
        }
    }

    rf_claim_base = NumpyHistogramRandomForest(n_estimators=28, max_depth=9, seed=RANDOM_SEED)
    rf_claim_base.fit(X_train_base, y_claim_train)
    pos_idx_base = int(np.where(rf_claim_base.classes_ == 1)[0][0])
    base_claim_prob = rf_claim_base.predict_proba(X_test_base)[:, pos_idx_base]
    base_claim_pred = (base_claim_prob >= 0.5).astype(np.int32)
    fpr_b, tpr_b, auc_b = roc_curve_and_auc(y_claim_test, base_claim_prob)
    claim_results["Baseline HistRF"] = {
        **classification_metrics(y_claim_test, base_claim_pred, average="binary"),
        "roc_auc": auc_b,
    }

    rf_claim_hybrid = NumpyHistogramRandomForest(n_estimators=36, max_depth=10, seed=RANDOM_SEED)
    rf_claim_hybrid.fit(X_train_hybrid, y_claim_train)
    pos_idx_hyb = int(np.where(rf_claim_hybrid.classes_ == 1)[0][0])
    hybrid_claim_prob = rf_claim_hybrid.predict_proba(X_test_hybrid)[:, pos_idx_hyb]
    hybrid_claim_pred = (hybrid_claim_prob >= 0.5).astype(np.int32)
    fpr_h, tpr_h, auc_h = roc_curve_and_auc(y_claim_test, hybrid_claim_prob)
    claim_results["FP-Growth + HistRF (Hybrid)"] = {
        **classification_metrics(y_claim_test, hybrid_claim_pred, average="binary"),
        "roc_auc": auc_h,
    }
    _save_pickle(rf_claim_hybrid, MODELS_DIR / "claim_hybrid_model.pkl")

    claim_roc_curves = {
        "Baseline HistRF": (fpr_b, tpr_b, auc_b),
        "FP-Growth + HistRF (Hybrid)": (fpr_h, tpr_h, auc_h),
    }

    # =========================================================
    # TASK C: Recommended Add-on Cross-Sell Prediction
    # =========================================================
    y_addon_all = feat_cols[TARGET_ADDON].astype(str)
    y_addon_train = y_addon_all[train_idx]
    y_addon_test = y_addon_all[test_idx]
    a_vals, a_counts = np.unique(y_addon_train, return_counts=True)
    majority_addon = str(a_vals[np.argmax(a_counts)])

    fp_addon_clf = FPGrowthAssociativeClassifier.from_csv(
        ADDON_RULES_PATH,
        default_class=majority_addon,
        prefix="Addon=",
    )
    fp_addon_preds, fp_addon_cov = fp_addon_clf.predict_batch(test_tokens)

    rf_addon_hybrid = NumpyHistogramRandomForest(n_estimators=32, max_depth=9, seed=RANDOM_SEED)
    rf_addon_hybrid.fit(X_train_hybrid, y_addon_train)
    rf_addon_pred = rf_addon_hybrid.predict(X_test_hybrid)
    _save_pickle(rf_addon_hybrid, MODELS_DIR / "addon_hybrid_model.pkl")

    addon_results = {
        "FP-Growth Rules": {
            **classification_metrics(y_addon_test, np.array(fp_addon_preds)),
            "rule_coverage": fp_addon_cov,
        },
        "FP-Growth + HistRF (Hybrid)": classification_metrics(y_addon_test, rf_addon_pred),
    }

    # Save diagnostic figures
    _save_visualizations(
        risk_results=risk_results,
        y_risk_test=y_risk_test,
        y_risk_pred=rf_hybrid_pred,
        claim_roc_curves=claim_roc_curves,
        feature_names=hybrid_feature_names,
        importances=rf_hybrid.feature_importances_,
        all_rules=fp_summary.get("all_rules", []),
    )

    top_features = sorted(
        zip(hybrid_feature_names, rf_hybrid.feature_importances_),
        key=lambda kv: kv[1],
        reverse=True,
    )[:20]

    r_vals, r_counts = np.unique(risk_all, return_counts=True)
    risk_dist = {str(k): int(v) for k, v in zip(r_vals, r_counts)}

    metrics_payload = {
        "dataset": {
            "total_records": int(len(risk_all)),
            "train_records": int(len(train_idx)),
            "test_records": int(len(test_idx)),
            "addon_classes": ADDON_CLASSES,
            "risk_distribution": risk_dist,
            "claim_rate": round(float(np.mean(y_claim_all)), 4),
        },
        "fp_growth": {
            "num_transactions": fp_summary["num_transactions"],
            "compressed_unique_baskets": fp_summary["compressed_unique_baskets"],
            "num_unique_items": fp_summary["num_unique_items"],
            "num_frequent_itemsets": fp_summary["num_frequent_itemsets"],
            "num_association_rules": fp_summary["num_association_rules"],
            "num_risk_rules": fp_summary["num_risk_rules"],
            "num_claim_rules": fp_summary["num_claim_rules"],
            "num_addon_rules": fp_summary["num_addon_rules"],
            "num_pattern_meta_features": len(pattern_specs),
            "mining_seconds": fp_summary["mining_seconds"],
        },
        "risk_tier_classification": risk_results,
        "claim_prediction": claim_results,
        "addon_recommendation": addon_results,
        "top_hybrid_features": [
            {"feature": name, "importance": round(float(val), 5)} for name, val in top_features
        ],
        "roc_curve_points": {
            "base_fpr": [round(float(x), 4) for x in fpr_b[:: max(1, len(fpr_b) // 80)]],
            "base_tpr": [round(float(x), 4) for x in tpr_b[:: max(1, len(tpr_b) // 80)]],
            "hybrid_fpr": [round(float(x), 4) for x in fpr_h[:: max(1, len(fpr_h) // 80)]],
            "hybrid_tpr": [round(float(x), 4) for x in tpr_h[:: max(1, len(tpr_h) // 80)]],
        },
        "confusion_matrix_risk": {
            "labels": RISK_TIERS,
            "matrix": confusion_matrix_np(y_risk_test, rf_hybrid_pred, labels=RISK_TIERS).tolist(),
        },
        "training_seconds": round(time.perf_counter() - t_start, 3),
    }

    with open(METRICS_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    return metrics_payload


if __name__ == "__main__":
    res = run_training_pipeline()
    print("Training completed in", res["training_seconds"], "s")
    print("Risk:", res["risk_tier_classification"])
    print("Claim:", res["claim_prediction"])

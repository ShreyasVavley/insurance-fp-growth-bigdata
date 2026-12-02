"""Unified inference engine combining FP-Growth rules with Hybrid NumPy ML models."""

from __future__ import annotations

import json
import pickle
from typing import Any

import numpy as np

from src.bigdata_etl import compute_engineered_features_dict, discretize_columns_to_tokens
from src.config import (
    ADDON_RULES_PATH,
    CLASS_RULES_CLAIM_PATH,
    CLASS_RULES_RISK_PATH,
    MODELS_DIR,
)
from src.fp_growth_engine import (
    PATTERN_SPECS_PATH,
    FPGrowthAssociativeClassifier,
    transform_tokens_with_fp_patterns,
)


def _load_pickle(path: Any) -> Any:
    with open(path, "rb") as f:
        return pickle.load(f)


class InsurancePredictor:
    """Loads trained FP-Growth rule engines and Hybrid ML models for single or batch scoring."""

    def __init__(self) -> None:
        self.preprocessor = _load_pickle(MODELS_DIR / "preprocessor.pkl")
        self.risk_model = _load_pickle(MODELS_DIR / "risk_hybrid_model.pkl")
        self.claim_model = _load_pickle(MODELS_DIR / "claim_hybrid_model.pkl")
        self.addon_model = _load_pickle(MODELS_DIR / "addon_hybrid_model.pkl")

        with open(PATTERN_SPECS_PATH, "r", encoding="utf-8") as f:
            self.pattern_specs = json.load(f)

        self.fp_risk_clf = FPGrowthAssociativeClassifier.from_csv(
            CLASS_RULES_RISK_PATH, default_class="Medium", prefix="RiskTier="
        )
        self.fp_claim_clf = FPGrowthAssociativeClassifier.from_csv(
            CLASS_RULES_CLAIM_PATH, default_class="No", prefix="Claim="
        )
        self.fp_addon_clf = FPGrowthAssociativeClassifier.from_csv(
            ADDON_RULES_PATH, default_class="Critical_Illness_Rider", prefix="Addon="
        )

    def _prepare_batch(self, records: list[dict[str, Any]]) -> tuple[np.ndarray, list[set[str]]]:
        keys = records[0].keys()
        cols = {k: np.array([r[k] for r in records]) for k in keys}
        feat_cols = compute_engineered_features_dict(cols)
        tok_cols = discretize_columns_to_tokens(feat_cols, include_targets=False)

        tok_lists = [tok_cols[k].tolist() for k in tok_cols]
        token_sets = [set(row) for row in zip(*tok_lists)]

        X_base = self.preprocessor.transform(feat_cols)
        fp_mat, _ = transform_tokens_with_fp_patterns(token_sets, self.pattern_specs)
        return np.hstack([X_base, fp_mat]), token_sets

    def predict_single(self, customer_record: dict[str, Any]) -> dict[str, Any]:
        """Predict risk tier, claim probability, and add-on recommendation for one customer."""
        X_hybrid, token_sets = self._prepare_batch([customer_record])
        tokens = token_sets[0]

        risk_probs_arr = self.risk_model.predict_proba(X_hybrid)[0]
        risk_pred = str(self.risk_model.classes_[int(np.argmax(risk_probs_arr))])
        risk_probs = {
            str(cls): round(float(prob), 4)
            for cls, prob in zip(self.risk_model.classes_, risk_probs_arr)
        }

        pos_idx = int(np.where(self.claim_model.classes_ == 1)[0][0])
        claim_prob = float(self.claim_model.predict_proba(X_hybrid)[0, pos_idx])
        claim_pred = "Yes" if claim_prob >= 0.5 else "No"

        addon_probs_arr = self.addon_model.predict_proba(X_hybrid)[0]
        addon_pred = str(self.addon_model.classes_[int(np.argmax(addon_probs_arr))])
        addon_ranking = sorted(
            [
                {"addon": str(cls), "probability": round(float(prob), 4)}
                for cls, prob in zip(self.addon_model.classes_, addon_probs_arr)
            ],
            key=lambda item: item["probability"],
            reverse=True,
        )

        fp_risk_info = self.fp_risk_clf.predict_one(tokens, top_k_vote=4)
        fp_claim_info = self.fp_claim_clf.predict_one(tokens, top_k_vote=3)
        fp_addon_info = self.fp_addon_clf.predict_one(tokens, top_k_vote=3)

        return {
            "risk_tier": risk_pred,
            "risk_probabilities": risk_probs,
            "claim_prediction": claim_pred,
            "claim_probability": round(claim_prob, 4),
            "recommended_addon": addon_pred,
            "addon_ranking": addon_ranking,
            "discretized_tokens": sorted(tokens),
            "fp_growth_explainability": {
                "risk_rule_prediction": fp_risk_info["prediction"],
                "risk_triggered_rules": fp_risk_info["triggered_rules"],
                "claim_rule_prediction": fp_claim_info["prediction"],
                "claim_triggered_rules": fp_claim_info["triggered_rules"],
                "addon_rule_prediction": fp_addon_info["prediction"],
                "addon_triggered_rules": fp_addon_info["triggered_rules"],
            },
        }

    def predict_batch(self, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Score a list of customer dictionaries."""
        if not records:
            return []
        X_hybrid, _ = self._prepare_batch(records)
        risk_preds = self.risk_model.predict(X_hybrid)
        pos_idx = int(np.where(self.claim_model.classes_ == 1)[0][0])
        claim_probs = self.claim_model.predict_proba(X_hybrid)[:, pos_idx]
        addon_preds = self.addon_model.predict(X_hybrid)

        scored: list[dict[str, Any]] = []
        for idx, rec in enumerate(records):
            out = dict(rec)
            cp = round(float(claim_probs[idx]), 4)
            out["predicted_risk_tier"] = str(risk_preds[idx])
            out["predicted_claim_prob"] = cp
            out["predicted_claim_status"] = "Yes" if cp >= 0.5 else "No"
            out["predicted_recommended_addon"] = str(addon_preds[idx])
            scored.append(out)
        return scored

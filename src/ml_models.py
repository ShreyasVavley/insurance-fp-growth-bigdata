"""Pure-NumPy Tabular Preprocessor, Softmax Logistic Regression, Histogram Random Forest, and Metrics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


class TabularPreprocessor:
    """Standardizes numeric features and one-hot encodes categorical features purely in NumPy."""

    def __init__(self, numeric_cols: list[str], categorical_cols: list[str]) -> None:
        self.numeric_cols = numeric_cols
        self.categorical_cols = categorical_cols
        self.means: np.ndarray | None = None
        self.stds: np.ndarray | None = None
        self.cat_vocab: dict[str, list[str]] = {}
        self.feature_names_: list[str] = []

    def fit_transform(self, cols: dict[str, np.ndarray], indices: np.ndarray) -> np.ndarray:
        num_mat = np.column_stack([np.asarray(cols[c][indices], dtype=np.float32) for c in self.numeric_cols])
        self.means = num_mat.mean(axis=0)
        self.stds = np.where(num_mat.std(axis=0) > 1e-6, num_mat.std(axis=0), 1.0)
        num_scaled = (num_mat - self.means) / self.stds

        cat_blocks: list[np.ndarray] = []
        cat_names: list[str] = []
        for c in self.categorical_cols:
            arr = cols[c][indices].astype(str)
            vocab = sorted(np.unique(arr).tolist())
            self.cat_vocab[c] = vocab
            for val in vocab:
                cat_blocks.append((arr == val).astype(np.float32))
                cat_names.append(f"{c}_{val}")

        self.feature_names_ = list(self.numeric_cols) + cat_names
        if cat_blocks:
            return np.column_stack([num_scaled] + cat_blocks).astype(np.float32)
        return num_scaled.astype(np.float32)

    def transform(self, cols: dict[str, np.ndarray], indices: np.ndarray | None = None) -> np.ndarray:
        assert self.means is not None and self.stds is not None
        if indices is None:
            num_mat = np.column_stack([np.asarray(cols[c], dtype=np.float32) for c in self.numeric_cols])
        else:
            num_mat = np.column_stack([np.asarray(cols[c][indices], dtype=np.float32) for c in self.numeric_cols])
        num_scaled = (num_mat - self.means) / self.stds

        cat_blocks: list[np.ndarray] = []
        for c in self.categorical_cols:
            arr = (cols[c] if indices is None else cols[c][indices]).astype(str)
            for val in self.cat_vocab[c]:
                cat_blocks.append((arr == val).astype(np.float32))

        if cat_blocks:
            return np.column_stack([num_scaled] + cat_blocks).astype(np.float32)
        return num_scaled.astype(np.float32)


class NumpyLogisticRegression:
    """L2-regularized multinomial Softmax Logistic Regression trained with Adam in NumPy."""

    def __init__(self, lr: float = 0.05, l2: float = 1e-4, epochs: int = 90, seed: int = 42) -> None:
        self.lr = lr
        self.l2 = l2
        self.epochs = epochs
        self.seed = seed
        self.classes_: np.ndarray = np.array([])
        self.W: np.ndarray | None = None
        self.b: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "NumpyLogisticRegression":
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        n_samples, n_features = X.shape
        n_classes = len(self.classes_)

        rng = np.random.default_rng(self.seed)
        W = rng.normal(0, 0.01, size=(n_features, n_classes)).astype(np.float32)
        b = np.zeros(n_classes, dtype=np.float32)

        mW = np.zeros_like(W)
        vW = np.zeros_like(W)
        mb = np.zeros_like(b)
        vb = np.zeros_like(b)
        beta1, beta2, eps = 0.9, 0.999, 1e-8

        Y_oh = np.zeros((n_samples, n_classes), dtype=np.float32)
        Y_oh[np.arange(n_samples), y_idx] = 1.0

        for t in range(1, self.epochs + 1):
            logits = X @ W + b
            logits -= logits.max(axis=1, keepdims=True)
            exp_l = np.exp(logits)
            probs = exp_l / exp_l.sum(axis=1, keepdims=True)

            diff = (probs - Y_oh) / n_samples
            gW = X.T @ diff + self.l2 * W
            gb = diff.sum(axis=0)

            mW = beta1 * mW + (1 - beta1) * gW
            vW = beta2 * vW + (1 - beta2) * (gW * gW)
            mb = beta1 * mb + (1 - beta1) * gb
            vb = beta2 * vb + (1 - beta2) * (gb * gb)

            mW_hat = mW / (1 - beta1**t)
            vW_hat = vW / (1 - beta2**t)
            mb_hat = mb / (1 - beta1**t)
            vb_hat = vb / (1 - beta2**t)

            W -= self.lr * mW_hat / (np.sqrt(vW_hat) + eps)
            b -= self.lr * mb_hat / (np.sqrt(vb_hat) + eps)

        self.W = W
        self.b = b
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        assert self.W is not None and self.b is not None
        logits = X @ self.W + self.b
        logits -= logits.max(axis=1, keepdims=True)
        exp_l = np.exp(logits)
        return exp_l / exp_l.sum(axis=1, keepdims=True)

    def predict(self, X: np.ndarray) -> np.ndarray:
        probs = self.predict_proba(X)
        return self.classes_[np.argmax(probs, axis=1)]


@dataclass
class _TreeNode:
    is_leaf: bool
    probs: np.ndarray
    feature_idx: int = -1
    threshold: float = 0.0
    left: "_TreeNode | None" = None
    right: "_TreeNode | None" = None


class NumpyHistogramRandomForest:
    """Fast quantile-binned Histogram Random Forest implemented purely in vectorized NumPy."""

    def __init__(
        self,
        n_estimators: int = 32,
        max_depth: int = 9,
        min_samples_leaf: int = 25,
        max_bins: int = 24,
        max_features_ratio: float = 0.40,
        seed: int = 42,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_bins = max_bins
        self.max_features_ratio = max_features_ratio
        self.seed = seed
        self.classes_: np.ndarray = np.array([])
        self.trees: list[_TreeNode] = []
        self.feature_importances_: np.ndarray = np.array([])

    def _compute_bin_edges(self, X: np.ndarray) -> list[np.ndarray]:
        edges: list[np.ndarray] = []
        quantiles = np.linspace(0.0, 1.0, self.max_bins + 1)[1:-1]
        for j in range(X.shape[1]):
            col = X[:, j]
            uniq = np.unique(col)
            if len(uniq) <= self.max_bins:
                if len(uniq) <= 1:
                    edges.append(np.array([], dtype=np.float32))
                else:
                    edges.append(((uniq[:-1] + uniq[1:]) * 0.5).astype(np.float32))
            else:
                q_vals = np.unique(np.quantile(col, quantiles)).astype(np.float32)
                edges.append(q_vals)
        return edges

    @staticmethod
    def _bin_matrix(X: np.ndarray, bin_edges: list[np.ndarray]) -> np.ndarray:
        n, m = X.shape
        X_binned = np.zeros((n, m), dtype=np.uint8)
        for j in range(m):
            e = bin_edges[j]
            if len(e) > 0:
                X_binned[:, j] = np.searchsorted(e, X[:, j], side="right").astype(np.uint8)
        return X_binned

    def _build_tree(
        self,
        X_binned: np.ndarray,
        y_idx: np.ndarray,
        row_idx: np.ndarray,
        depth: int,
        n_classes: int,
        bin_edges: list[np.ndarray],
        rng: np.random.Generator,
        importances: np.ndarray,
    ) -> _TreeNode:
        y_node = y_idx[row_idx]
        counts = np.bincount(y_node, minlength=n_classes).astype(np.float32)
        n_node = len(row_idx)
        probs = counts / max(n_node, 1)

        if depth >= self.max_depth or n_node < 2 * self.min_samples_leaf or np.count_nonzero(counts) <= 1:
            return _TreeNode(is_leaf=True, probs=probs)

        parent_gini = 1.0 - float(np.sum(probs * probs))
        n_features = X_binned.shape[1]
        k_feats = max(4, int(n_features * self.max_features_ratio))
        cand_feats = rng.choice(n_features, size=min(k_feats, n_features), replace=False)

        best_gain = 1e-7
        best_feat = -1
        best_bin = -1

        for feat in cand_feats:
            edges = bin_edges[feat]
            n_bins = len(edges) + 1
            if n_bins <= 1:
                continue
            bins = X_binned[row_idx, feat]
            # Vectorized 2D histogram: (n_bins, n_classes) via flat bincount
            flat_idx = bins.astype(np.int32) * n_classes + y_node
            hist = np.bincount(flat_idx, minlength=n_bins * n_classes).reshape(n_bins, n_classes).astype(np.float32)

            left_counts = np.cumsum(hist[:-1], axis=0)
            left_totals = left_counts.sum(axis=1)
            right_counts = counts - left_counts
            right_totals = n_node - left_totals

            valid = (left_totals >= self.min_samples_leaf) & (right_totals >= self.min_samples_leaf)
            if not np.any(valid):
                continue

            l_tot_safe = np.where(valid, left_totals, 1.0)
            r_tot_safe = np.where(valid, right_totals, 1.0)

            gini_l = 1.0 - np.sum((left_counts / l_tot_safe[:, None]) ** 2, axis=1)
            gini_r = 1.0 - np.sum((right_counts / r_tot_safe[:, None]) ** 2, axis=1)
            weighted_gini = (left_totals * gini_l + right_totals * gini_r) / n_node
            gains = np.where(valid, parent_gini - weighted_gini, -1.0)

            local_best = int(np.argmax(gains))
            if gains[local_best] > best_gain:
                best_gain = float(gains[local_best])
                best_feat = int(feat)
                best_bin = local_best

        if best_feat == -1:
            return _TreeNode(is_leaf=True, probs=probs)

        importances[best_feat] += best_gain * n_node
        threshold = float(bin_edges[best_feat][best_bin])
        left_mask = X_binned[row_idx, best_feat] <= best_bin
        left_idx = row_idx[left_mask]
        right_idx = row_idx[~left_mask]

        left_node = self._build_tree(
            X_binned, y_idx, left_idx, depth + 1, n_classes, bin_edges, rng, importances
        )
        right_node = self._build_tree(
            X_binned, y_idx, right_idx, depth + 1, n_classes, bin_edges, rng, importances
        )
        return _TreeNode(
            is_leaf=False,
            probs=probs,
            feature_idx=best_feat,
            threshold=threshold,
            left=left_node,
            right=right_node,
        )

    def fit(self, X: np.ndarray, y: np.ndarray) -> "NumpyHistogramRandomForest":
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        n_samples, n_features = X.shape
        n_classes = len(self.classes_)

        bin_edges = self._compute_bin_edges(X)
        X_binned = self._bin_matrix(X, bin_edges)

        rng = np.random.default_rng(self.seed)
        importances = np.zeros(n_features, dtype=np.float64)
        self.trees = []

        for _ in range(self.n_estimators):
            boot_idx = rng.integers(0, n_samples, size=n_samples)
            tree = self._build_tree(
                X_binned, y_idx, boot_idx, 0, n_classes, bin_edges, rng, importances
            )
            self.trees.append(tree)

        total_imp = importances.sum()
        self.feature_importances_ = importances / total_imp if total_imp > 0 else importances
        return self

    def _predict_tree_proba(self, node: _TreeNode, X: np.ndarray, row_idx: np.ndarray, out: np.ndarray) -> None:
        if node.is_leaf or len(row_idx) == 0:
            out[row_idx] = node.probs
            return
        go_left = X[row_idx, node.feature_idx] <= node.threshold
        if node.left is not None and np.any(go_left):
            self._predict_tree_proba(node.left, X, row_idx[go_left], out)
        if node.right is not None and np.any(~go_left):
            self._predict_tree_proba(node.right, X, row_idx[~go_left], out)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        n_samples = X.shape[0]
        n_classes = len(self.classes_)
        total_probs = np.zeros((n_samples, n_classes), dtype=np.float32)
        all_idx = np.arange(n_samples)
        for tree in self.trees:
            buf = np.zeros((n_samples, n_classes), dtype=np.float32)
            self._predict_tree_proba(tree, X, all_idx, buf)
            total_probs += buf
        return total_probs / max(len(self.trees), 1)

    def predict(self, X: np.ndarray) -> np.ndarray:
        probs = self.predict_proba(X)
        return self.classes_[np.argmax(probs, axis=1)]


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray, average: str = "weighted") -> dict[str, float]:
    """Compute accuracy, precision, recall, and F1 purely in NumPy."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    acc = float(np.mean(y_true == y_pred))

    if average == "binary":
        tp = float(np.sum((y_true == 1) & (y_pred == 1)))
        fp = float(np.sum((y_true == 0) & (y_pred == 1)))
        fn = float(np.sum((y_true == 1) & (y_pred == 0)))
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        return {
            "accuracy": round(acc, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1_weighted": round(f1, 4),
        }

    classes = np.unique(y_true)
    total = len(y_true)
    prec_w = 0.0
    rec_w = 0.0
    f1_w = 0.0
    for cls in classes:
        support = float(np.sum(y_true == cls))
        tp = float(np.sum((y_true == cls) & (y_pred == cls)))
        fp = float(np.sum((y_true != cls) & (y_pred == cls)))
        fn = float(np.sum((y_true == cls) & (y_pred != cls)))
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
        w = support / max(total, 1)
        prec_w += w * p
        rec_w += w * r
        f1_w += w * f

    return {
        "accuracy": round(acc, 4),
        "precision": round(prec_w, 4),
        "recall": round(rec_w, 4),
        "f1_weighted": round(f1_w, 4),
    }


def confusion_matrix_np(y_true: np.ndarray, y_pred: np.ndarray, labels: list[str]) -> np.ndarray:
    """Compute confusion matrix ordered by `labels`."""
    k = len(labels)
    idx_map = {lbl: i for i, lbl in enumerate(labels)}
    cm = np.zeros((k, k), dtype=np.int64)
    for yt, yp in zip(y_true, y_pred):
        if yt in idx_map and yp in idx_map:
            cm[idx_map[yt], idx_map[yp]] += 1
    return cm


def roc_curve_and_auc(y_true: np.ndarray, y_scores: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute ROC curve (FPR, TPR) and trapezoidal AUC purely in NumPy."""
    y_true = np.asarray(y_true, dtype=np.int32)
    y_scores = np.asarray(y_scores, dtype=np.float64)
    order = np.argsort(-y_scores, kind="mergesort")
    y_sorted = y_true[order]

    pos_total = max(float(np.sum(y_true == 1)), 1.0)
    neg_total = max(float(np.sum(y_true == 0)), 1.0)

    tps = np.cumsum(y_sorted == 1) / pos_total
    fps = np.cumsum(y_sorted == 0) / neg_total

    fpr = np.concatenate([[0.0], fps, [1.0]])
    tpr = np.concatenate([[0.0], tps, [1.0]])
    auc_val = float(np.trapezoid(tpr, fpr)) if hasattr(np, "trapezoid") else float(np.trapz(tpr, fpr))
    return fpr, tpr, round(auc_val, 4)

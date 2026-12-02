"""Exact FP-Tree & FP-Growth Frequent Pattern Mining, Rule Extraction, and Associative Classifier."""

from __future__ import annotations

import csv
import itertools
import json
import math
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from src.config import (
    ADDON_RULES_PATH,
    ASSOCIATION_RULES_PATH,
    CLASS_RULES_CLAIM_PATH,
    CLASS_RULES_RISK_PATH,
    FREQUENT_ITEMSETS_PATH,
    MAX_ITEMSET_LEN,
    MIN_CONFIDENCE,
    MIN_LIFT,
    MIN_SUPPORT,
    MODELS_DIR,
    TOP_PATTERN_FEATURES,
    TRANSACTIONS_PARQUET_PATH,
    ensure_directories,
)

PATTERN_SPECS_PATH = MODELS_DIR / "fp_pattern_specs.json"


class FPNode:
    """Node in an FP-Tree storing item label, support count, parent, children, and node-link."""

    __slots__ = ("item", "count", "parent", "children", "link")

    def __init__(self, item: str | None, count: int, parent: "FPNode | None") -> None:
        self.item = item
        self.count = count
        self.parent = parent
        self.children: dict[str, FPNode] = {}
        self.link: FPNode | None = None


class FPTree:
    """Compressed prefix-tree representation of weighted transactions for FP-Growth."""

    def __init__(self, transactions: list[tuple[list[str], int]], min_count: int) -> None:
        self.header_table: dict[str, list[Any]] = {}
        self.root = FPNode(None, 1, None)

        item_counts: Counter[str] = Counter()
        for items, weight in transactions:
            for item in items:
                item_counts[item] += weight

        frequent = {item: cnt for item, cnt in item_counts.items() if cnt >= min_count}
        if not frequent:
            return

        # Header table: item -> [total_count, head_node, tail_node]
        for item, cnt in sorted(frequent.items(), key=lambda kv: (-kv[1], kv[0])):
            self.header_table[item] = [cnt, None, None]

        rank = {item: idx for idx, item in enumerate(self.header_table.keys())}

        for items, weight in transactions:
            ordered = [it for it in items if it in rank]
            if not ordered:
                continue
            ordered.sort(key=lambda it: rank[it])
            self._insert_tree(ordered, self.root, weight)

    def _insert_tree(self, items: list[str], node: FPNode, weight: int) -> None:
        curr = node
        for item in items:
            child = curr.children.get(item)
            if child is not None:
                child.count += weight
            else:
                child = FPNode(item, weight, curr)
                curr.children[item] = child
                header_entry = self.header_table[item]
                if header_entry[1] is None:
                    header_entry[1] = child
                    header_entry[2] = child
                else:
                    header_entry[2].link = child
                    header_entry[2] = child
            curr = child

    def is_single_path(self) -> list[tuple[str, int]] | None:
        """Return path nodes if this FP-Tree is a single unbranched chain, else None."""
        path: list[tuple[str, int]] = []
        curr = self.root
        while curr.children:
            if len(curr.children) > 1:
                return None
            curr = next(iter(curr.children.values()))
            if curr.item is not None:
                path.append((curr.item, curr.count))
        return path

    def conditional_pattern_base(self, item: str) -> list[tuple[list[str], int]]:
        """Traverse node-link chain for `item` to collect conditional prefix paths."""
        patterns: list[tuple[list[str], int]] = []
        node = self.header_table[item][1]
        while node is not None:
            prefix: list[str] = []
            parent = node.parent
            while parent is not None and parent.item is not None:
                prefix.append(parent.item)
                parent = parent.parent
            if prefix:
                patterns.append((prefix, node.count))
            node = node.link
        return patterns


def _mine_fp_tree(
    tree: FPTree,
    min_count: int,
    prefix: tuple[str, ...],
    max_len: int,
    frequent_itemsets: dict[frozenset[str], int],
) -> None:
    """Recursively mine frequent itemsets from an FP-Tree using conditional FP-Trees."""
    if not tree.header_table:
        return

    single_path = tree.is_single_path()
    if single_path is not None and len(prefix) > 0:
        # Emit all combinations along the single path up to max_len
        remaining = max_len - len(prefix)
        if remaining <= 0:
            return
        max_r = min(remaining, len(single_path))
        for r in range(1, max_r + 1):
            for combo in itertools.combinations(single_path, r):
                items = prefix + tuple(it for it, _ in combo)
                cnt = min(c for _, c in combo)
                key = frozenset(items)
                if cnt > frequent_itemsets.get(key, 0):
                    frequent_itemsets[key] = cnt
        return

    # Process items in ascending support order
    items_asc = sorted(tree.header_table.items(), key=lambda kv: (kv[1][0], kv[0]))
    for item, header_info in items_asc:
        new_prefix = prefix + (item,)
        if len(new_prefix) > max_len:
            continue
        key = frozenset(new_prefix)
        frequent_itemsets[key] = header_info[0]

        if len(new_prefix) < max_len:
            cond_base = tree.conditional_pattern_base(item)
            if cond_base:
                cond_tree = FPTree(cond_base, min_count=min_count)
                if cond_tree.header_table:
                    _mine_fp_tree(cond_tree, min_count, new_prefix, max_len, frequent_itemsets)


@dataclass
class MinedRule:
    """Structured representation of a mined FP-Growth association rule."""

    antecedents: tuple[str, ...]
    consequent: str
    support: float
    confidence: float
    lift: float
    conviction: float


def _format_itemset(items: frozenset[str] | set[str] | tuple[str, ...] | list[str]) -> str:
    return ", ".join(sorted(items))


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def mine_fp_growth_rules(
    baskets: list[list[str]],
    min_support: float = MIN_SUPPORT,
    min_confidence: float = MIN_CONFIDENCE,
    min_lift: float = MIN_LIFT,
    max_len: int = MAX_ITEMSET_LEN,
    save_outputs: bool = True,
) -> dict[str, Any]:
    """Run FP-Growth on discretized insurance transaction baskets and extract categorized rules."""
    ensure_directories()
    t0 = time.perf_counter()

    n_tx = len(baskets)
    if n_tx == 0:
        raise ValueError("Cannot run FP-Growth on empty transaction list.")

    # Compress identical baskets with multiplicity counts for Big Data speed
    compressed_counts: Counter[tuple[str, ...]] = Counter()
    unique_items: set[str] = set()
    for b in baskets:
        dedup = tuple(sorted(set(b)))
        compressed_counts[dedup] += 1
        unique_items.update(dedup)

    weighted_tx = [(list(items), cnt) for items, cnt in compressed_counts.items()]
    mining_support = max(min_support, 0.025)
    min_count = max(2, int(math.ceil(mining_support * n_tx)))

    tree = FPTree(weighted_tx, min_count=min_count)
    freq_counts: dict[frozenset[str], int] = {}
    _mine_fp_tree(tree, min_count=min_count, prefix=(), max_len=max_len, frequent_itemsets=freq_counts)

    if not freq_counts:
        raise RuntimeError("FP-Growth produced zero frequent itemsets; try lowering min_support.")

    support_map = {itemset: cnt / n_tx for itemset, cnt in freq_counts.items()}

    # Export frequent itemsets
    freq_rows = sorted(
        [
            {
                "itemset_str": _format_itemset(iset),
                "length": len(iset),
                "support": round(sup, 5),
            }
            for iset, sup in support_map.items()
        ],
        key=lambda r: (-r["support"], -r["length"], r["itemset_str"]),
    )
    if save_outputs:
        _write_csv(FREQUENT_ITEMSETS_PATH, ["itemset_str", "length", "support"], freq_rows[:5000])

    # Generate rules (A -> c) for all itemsets of length >= 2
    target_prefixes = ("RiskTier=", "Claim=", "Addon=")
    all_rules: list[dict[str, Any]] = []
    risk_rules: list[dict[str, Any]] = []
    claim_rules: list[dict[str, Any]] = []
    addon_rules: list[dict[str, Any]] = []

    for itemset, sup_ab in support_map.items():
        if len(itemset) < 2:
            continue
        for consequent_item in itemset:
            ante = itemset - {consequent_item}
            sup_a = support_map.get(ante)
            sup_b = support_map.get(frozenset((consequent_item,)))
            if not sup_a or not sup_b:
                continue
            conf = sup_ab / sup_a
            if conf < min_confidence:
                continue
            lift = conf / sup_b
            if lift < min_lift:
                continue

            leverage = sup_ab - (sup_a * sup_b)
            conviction = (1.0 - sup_b) / (1.0 - conf) if conf < 0.999999 else 999.0

            row = {
                "antecedents_str": _format_itemset(ante),
                "consequents_str": consequent_item,
                "support": round(sup_ab, 5),
                "confidence": round(conf, 5),
                "lift": round(lift, 5),
                "leverage": round(leverage, 5),
                "conviction": round(min(conviction, 999.0), 4),
                "rule_len": len(itemset),
            }
            all_rules.append(row)

            # Predictive Class Association Rules must have zero target tokens in antecedents
            if not any(tok.startswith(target_prefixes) for tok in ante):
                if consequent_item.startswith("RiskTier="):
                    risk_rules.append(row)
                elif consequent_item.startswith("Claim="):
                    claim_rules.append(row)
                elif consequent_item.startswith("Addon="):
                    addon_rules.append(row)

    all_rules.sort(key=lambda r: (-r["lift"], -r["confidence"], -r["support"]))
    risk_rules.sort(key=lambda r: (-r["confidence"], -r["lift"], -r["support"]))
    claim_rules.sort(key=lambda r: (-r["confidence"], -r["lift"], -r["support"]))
    addon_rules.sort(key=lambda r: (-r["confidence"], -r["lift"], -r["support"]))

    cols = [
        "antecedents_str",
        "consequents_str",
        "support",
        "confidence",
        "lift",
        "leverage",
        "conviction",
        "rule_len",
    ]
    if save_outputs:
        _write_csv(ASSOCIATION_RULES_PATH, cols, all_rules[:2500])
        _write_csv(CLASS_RULES_RISK_PATH, cols, risk_rules)
        _write_csv(CLASS_RULES_CLAIM_PATH, cols, claim_rules)
        _write_csv(ADDON_RULES_PATH, cols, addon_rules)

    elapsed = round(time.perf_counter() - t0, 3)
    return {
        "num_transactions": n_tx,
        "compressed_unique_baskets": len(weighted_tx),
        "num_unique_items": len(unique_items),
        "num_frequent_itemsets": len(freq_counts),
        "num_association_rules": len(all_rules),
        "num_risk_rules": len(risk_rules),
        "num_claim_rules": len(claim_rules),
        "num_addon_rules": len(addon_rules),
        "mining_seconds": elapsed,
        "all_rules": all_rules,
        "risk_rules": risk_rules,
        "claim_rules": claim_rules,
        "addon_rules": addon_rules,
    }


def _parse_rules_table(rules_csv_path: Path) -> list[MinedRule]:
    """Load saved Class Association Rules CSV into structured MinedRule objects."""
    if not rules_csv_path.exists():
        return []
    parsed: list[MinedRule] = []
    with open(rules_csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            ante = tuple(item.strip() for item in row["antecedents_str"].split(",") if item.strip())
            cons = row["consequents_str"].strip()
            conv = float(row["conviction"])
            parsed.append(
                MinedRule(
                    antecedents=ante,
                    consequent=cons,
                    support=float(row["support"]),
                    confidence=float(row["confidence"]),
                    lift=float(row["lift"]),
                    conviction=conv if math.isfinite(conv) else 10.0,
                )
            )
    parsed.sort(key=lambda r: (r.confidence, r.lift, r.support, -len(r.antecedents)), reverse=True)
    return parsed


class FPGrowthAssociativeClassifier:
    """CBA-style interpretable associative classifier built from FP-Growth Class Association Rules."""

    def __init__(self, rules: list[MinedRule], default_class: str, prefix: str, max_rules_per_class: int = 120) -> None:
        # Keep top rules per target class and pre-freeze antecedent sets for fast batch matching
        per_class_counts: Counter[str] = Counter()
        filtered: list[MinedRule] = []
        for r in rules:
            if per_class_counts[r.consequent] < max_rules_per_class:
                filtered.append(r)
                per_class_counts[r.consequent] += 1
        self.rules = filtered
        self._rule_antes = [frozenset(r.antecedents) for r in self.rules]
        self.default_class = default_class
        self.prefix = prefix

    @classmethod
    def from_csv(cls, rules_csv_path: Path, default_class: str, prefix: str) -> "FPGrowthAssociativeClassifier":
        return cls(rules=_parse_rules_table(rules_csv_path), default_class=default_class, prefix=prefix)

    def predict_one(self, token_set: set[str] | frozenset[str], top_k_vote: int = 5) -> dict[str, Any]:
        """Predict class label for one discretized token basket and return matched rules."""
        matched: list[MinedRule] = []
        for rule, ante_set in zip(self.rules, self._rule_antes):
            if ante_set.issubset(token_set):
                matched.append(rule)
                if len(matched) >= top_k_vote:
                    break

        if not matched:
            return {
                "prediction": self.default_class,
                "matched": False,
                "confidence": 0.0,
                "triggered_rules": [],
            }

        class_scores: dict[str, float] = {}
        for r in matched:
            label = r.consequent.removeprefix(self.prefix)
            class_scores[label] = class_scores.get(label, 0.0) + (r.confidence * math.log1p(r.lift))

        best_label = max(class_scores.items(), key=lambda kv: kv[1])[0]
        top_conf = max(r.confidence for r in matched if r.consequent.removeprefix(self.prefix) == best_label)
        return {
            "prediction": best_label,
            "matched": True,
            "confidence": round(float(top_conf), 4),
            "triggered_rules": [
                {
                    "antecedents": list(r.antecedents),
                    "consequent": r.consequent,
                    "support": round(r.support, 4),
                    "confidence": round(r.confidence, 4),
                    "lift": round(r.lift, 4),
                }
                for r in matched
            ],
        }

    def predict_batch(self, token_rows: list[set[str]]) -> tuple[list[str], float]:
        """Predict labels for a batch of token sets and return (predictions, rule_coverage)."""
        preds: list[str] = []
        matched_count = 0
        for row_tokens in token_rows:
            res = self.predict_one(row_tokens, top_k_vote=3)
            preds.append(res["prediction"])
            if res["matched"]:
                matched_count += 1
        coverage = matched_count / max(len(token_rows), 1)
        return preds, round(coverage, 4)


def build_pattern_feature_specs(top_k: int = TOP_PATTERN_FEATURES) -> list[dict[str, Any]]:
    """Select balanced top discriminative FP-Growth rules across Risk & Claim classes as meta-features."""
    ensure_directories()
    selected: list[dict[str, Any]] = []
    seen_antes: set[tuple[str, ...]] = set()

    for csv_path, group_name in ((CLASS_RULES_RISK_PATH, "risk"), (CLASS_RULES_CLAIM_PATH, "claim")):
        rules = _parse_rules_table(csv_path)
        by_target: dict[str, list[MinedRule]] = defaultdict(list)
        for r in rules:
            by_target[r.consequent].append(r)

        per_class_quota = max(2, top_k // max(len(by_target) * 2, 2))
        for _, target_rules in sorted(by_target.items()):
            ranked = sorted(target_rules, key=lambda r: (r.lift * r.confidence, r.support), reverse=True)
            added = 0
            for r in ranked:
                if r.antecedents in seen_antes:
                    continue
                seen_antes.add(r.antecedents)
                selected.append(
                    {
                        "name": f"fp_pat_{len(selected):02d}",
                        "group": group_name,
                        "antecedents": list(r.antecedents),
                        "consequent": r.consequent,
                        "confidence": round(r.confidence, 4),
                        "lift": round(r.lift, 4),
                        "support": round(r.support, 4),
                    }
                )
                added += 1
                if added >= per_class_quota or len(selected) >= top_k:
                    break
            if len(selected) >= top_k:
                break

    with open(PATTERN_SPECS_PATH, "w", encoding="utf-8") as f:
        json.dump(selected, f, indent=2)
    return selected


def transform_tokens_with_fp_patterns(
    token_sets: list[set[str]],
    pattern_specs: list[dict[str, Any]],
) -> tuple[np.ndarray, list[str]]:
    """Create NumPy matrix of FP-Growth pattern indicators and aggregate class confidence scores."""
    n = len(token_sets)
    cols: list[np.ndarray] = []
    names: list[str] = []

    risk_low_score = np.zeros(n, dtype=np.float32)
    risk_med_score = np.zeros(n, dtype=np.float32)
    risk_high_score = np.zeros(n, dtype=np.float32)
    claim_yes_score = np.zeros(n, dtype=np.float32)

    for spec in pattern_specs:
        ante_set = set(spec["antecedents"])
        col = np.fromiter((1.0 if ante_set.issubset(ts) else 0.0 for ts in token_sets), dtype=np.float32, count=n)
        cols.append(col)
        names.append(spec["name"])

        conf = float(spec["confidence"])
        cons = spec["consequent"]
        if cons == "RiskTier=Low":
            risk_low_score += col * conf
        elif cons == "RiskTier=Medium":
            risk_med_score += col * conf
        elif cons == "RiskTier=High":
            risk_high_score += col * conf
        elif cons == "Claim=Yes":
            claim_yes_score += col * conf

    cols.extend([risk_low_score, risk_med_score, risk_high_score, claim_yes_score])
    names.extend(["fp_agg_risk_low", "fp_agg_risk_med", "fp_agg_risk_high", "fp_agg_claim_yes"])
    return np.column_stack(cols), names


def load_baskets_from_transactions_parquet(path: Path = TRANSACTIONS_PARQUET_PATH) -> list[list[str]]:
    """Read transaction Parquet via PyArrow and return row baskets."""
    tbl = pq.read_table(path)
    cols = [tbl[c].to_pylist() for c in tbl.column_names if c != "customer_id"]
    return [list(row) for row in zip(*cols)]

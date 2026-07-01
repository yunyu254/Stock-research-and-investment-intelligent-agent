from __future__ import annotations

import json
from datetime import date

import numpy as np

from services.forecast.baseline import _build_action, _clip, _relative_volatility, _sigmoid
from services.forecast.trainer import (
    FEATURE_COLUMNS,
    MODEL_TARGETS,
    _apply_probability_offset,
    _build_trained_action,
    _build_training_rows,
    _choose_threshold,
    _sigmoid_array,
)
from shared.config import settings


def _compute_baseline_probabilities(row: dict) -> dict[str, float]:
    momentum_5 = float(row.get("momentum_5") or 0.0)
    momentum_20 = float(row.get("momentum_20") or 0.0)
    net_sentiment = float(row.get("net_sentiment_30d") or 0.0)
    evidence_count = float(row.get("evidence_count_30d") or 0.0)
    peer_momentum_20_avg = float(row.get("peer_momentum_20_avg") or 0.0)
    peer_relative_strength_20_avg = float(row.get("peer_relative_strength_20_avg") or 0.0)
    peer_positive_ratio_20 = float(row.get("peer_positive_ratio_20") or 0.0)
    cross_layer_support = float(row.get("cross_layer_support_score_30d") or 0.0)
    opposing_pressure = float(row.get("weighted_opposing_score_30d") or 0.0)
    macro_support = float(row.get("weighted_macro_score_30d") or 0.0)
    layer_coverage = float(row.get("research_layer_coverage_30d") or 0.0)
    market_risk = float(row.get("market_risk") or 0.5)
    liquidity_score = float(row.get("liquidity_score") or 0.5)
    relative_volatility = _relative_volatility(
        float(row.get("relative_volatility_5") or 0.0),
        1.0,
    )

    signal_5 = (
        5.8 * momentum_5
        + 0.06 * net_sentiment
        + 0.12 * evidence_count
        + 1.0 * peer_momentum_20_avg
        + 0.30 * peer_relative_strength_20_avg
        + 0.02 * cross_layer_support
        + 0.02 * macro_support
        + 0.10 * (liquidity_score - 0.5)
        - 0.03 * opposing_pressure
        - 2.2 * relative_volatility
        - 0.45 * market_risk
    )
    signal_20 = (
        4.0 * momentum_20
        + 1.4 * momentum_5
        + 0.05 * net_sentiment
        + 0.12 * evidence_count
        + 2.2 * peer_momentum_20_avg
        + 0.60 * peer_relative_strength_20_avg
        + 0.25 * peer_positive_ratio_20
        + 0.03 * cross_layer_support
        + 0.03 * macro_support
        + 0.02 * layer_coverage
        + 0.20 * (liquidity_score - 0.5)
        - 0.04 * opposing_pressure
        - 1.8 * relative_volatility
        - 0.42 * market_risk
    )
    signal_60 = (
        4.6 * momentum_20
        + 0.04 * net_sentiment
        + 0.10 * evidence_count
        + 1.8 * peer_momentum_20_avg
        + 0.80 * peer_relative_strength_20_avg
        + 0.20 * peer_positive_ratio_20
        + 0.025 * cross_layer_support
        + 0.04 * macro_support
        + 0.015 * layer_coverage
        + 0.25 * (liquidity_score - 0.5)
        - 0.03 * opposing_pressure
        - 1.2 * relative_volatility
        - 0.35 * market_risk
    )

    p_up_5 = _clip(_sigmoid(signal_5))
    p_up_20 = _clip(_sigmoid(signal_20))
    p_up_60 = _clip(_sigmoid(signal_60))
    return {
        "p_up_5": p_up_5,
        "p_up_20": p_up_20,
        "p_up_60": p_up_60,
    }


def _compute_trained_probabilities(row: dict, artifact: dict) -> dict[str, float]:
    feature_means = np.array(artifact["feature_means"], dtype=np.float64)
    feature_stds = np.array(artifact["feature_stds"], dtype=np.float64)
    target_models = artifact["target_models"]
    x_raw = np.array([float(row[column] or 0.0) for column in FEATURE_COLUMNS], dtype=np.float64)
    x = (x_raw - feature_means) / np.where(feature_stds == 0, 1.0, feature_stds)

    probabilities: dict[str, float] = {}
    for target_label, probability_key in MODEL_TARGETS:
        model_payload = target_models.get(target_label)
        if model_payload is None:
            probabilities[probability_key] = 0.5
            continue
        weights = np.array(model_payload["weights"], dtype=np.float64)
        bias = float(model_payload["bias"])
        calibration_offset = float(model_payload.get("calibration_offset", 0.0))
        raw_probability = float(_sigmoid_array(np.array([x @ weights + bias]))[0])
        probabilities[probability_key] = _apply_probability_offset(raw_probability, calibration_offset)
    return probabilities


def _compute_binary_metrics(probs: np.ndarray, labels: np.ndarray, threshold: float) -> dict[str, float]:
    preds = (probs >= threshold).astype(int)
    tp = int(np.sum((preds == 1) & (labels == 1)))
    tn = int(np.sum((preds == 0) & (labels == 0)))
    fp = int(np.sum((preds == 1) & (labels == 0)))
    fn = int(np.sum((preds == 0) & (labels == 1)))
    recall_pos = tp / max(tp + fn, 1)
    recall_neg = tn / max(tn + fp, 1)
    precision = tp / max(tp + fp, 1)
    return {
        "threshold": float(threshold),
        "accuracy": float(np.mean(preds == labels)),
        "precision": float(precision),
        "recall_pos": float(recall_pos),
        "recall_neg": float(recall_neg),
        "balanced_accuracy": float((recall_pos + recall_neg) / 2),
        "brier_score": float(np.mean((probs - labels) ** 2)),
        "positive_rate": float(np.mean(labels)),
        "mean_probability": float(np.mean(probs)),
        "count": int(len(labels)),
    }


def _compute_baseline_latest_action(row: dict, probs: dict[str, float]) -> str:
    momentum_5 = float(row.get("momentum_5") or 0.0)
    momentum_20 = float(row.get("momentum_20") or 0.0)
    relative_volatility = float(row.get("relative_volatility_5") or 0.0)
    market_risk = float(row.get("market_risk") or 0.5)
    liquidity_score = float(row.get("liquidity_score") or 0.5)
    net_sentiment = float(row.get("net_sentiment_30d") or 0.0)
    evidence_count = float(row.get("evidence_count_30d") or 0.0)
    peer_momentum_20_avg = float(row.get("peer_momentum_20_avg") or 0.0)
    peer_relative_strength_20_avg = float(row.get("peer_relative_strength_20_avg") or 0.0)
    opposing_pressure = float(row.get("weighted_opposing_score_30d") or 0.0)
    layer_coverage = float(row.get("research_layer_coverage_30d") or 0.0)

    risk_score = _clip(
        0.28
        + market_risk * 0.35
        + relative_volatility * 1.60
        + max(-momentum_5, 0.0) * 0.45
        + max(-momentum_20, 0.0) * 0.55
        - max(momentum_20, 0.0) * 0.25
        - liquidity_score * 0.15
        - max(peer_momentum_20_avg, 0.0) * 0.12
        - max(peer_relative_strength_20_avg, 0.0) * 0.08
        + opposing_pressure * 0.02
    )
    uncertainty_score = _clip(
        0.20
        + abs(probs["p_up_5"] - probs["p_up_20"]) * 0.55
        + abs(probs["p_up_20"] - probs["p_up_60"]) * 0.35
        + min(abs(net_sentiment), 5.0) * 0.02
        + (0.05 if evidence_count == 0 else 0.0)
        + (0.03 if layer_coverage <= 1 else 0.0)
    )
    action_label, _ = _build_action(
        probs["p_up_20"],
        probs["p_up_60"],
        risk_score,
        uncertainty_score,
    )
    return action_label


def _compute_trained_latest_action(row: dict, probs: dict[str, float], artifact: dict) -> str:
    threshold_20 = float(artifact["target_models"].get("y_up_20", {}).get("decision_threshold", 0.5))
    threshold_60 = float(artifact["target_models"].get("y_up_60", {}).get("decision_threshold", 0.5))
    momentum_5 = float(row.get("momentum_5") or 0.0)
    momentum_20 = float(row.get("momentum_20") or 0.0)
    market_risk = float(row.get("market_risk") or 0.5)
    liquidity_score = float(row.get("liquidity_score") or 0.5)
    relative_volatility = float(row.get("relative_volatility_5") or 0.0)
    return_volatility = float(row.get("return_volatility_5") or 0.0)
    relative_strength_20 = float(row.get("relative_strength_20") or 0.0)
    evidence_count = float(row.get("evidence_count_30d") or 0.0)

    risk_score = _clip(
        0.22
        + market_risk * 0.35
        + relative_volatility * 1.55
        + max(return_volatility, 0.0) * 0.35
        + max(-momentum_5, 0.0) * 0.35
        + max(-momentum_20, 0.0) * 0.45
        - max(probs["p_up_20"] - 0.5, 0.0) * 0.30
        - liquidity_score * 0.12
    )
    uncertainty_score = _clip(
        0.18
        + abs(probs["p_up_5"] - probs["p_up_20"]) * 0.45
        + abs(probs["p_up_20"] - probs["p_up_60"]) * 0.30
        + (0.06 if evidence_count == 0 else 0.0)
        + (0.04 if abs(relative_strength_20) < 0.01 else 0.0)
    )
    action_label, _ = _build_trained_action(
        p20=probs["p_up_20"],
        p60=probs["p_up_60"],
        threshold20=threshold_20,
        threshold60=threshold_60,
        risk=risk_score,
        uncertainty=uncertainty_score,
        relative_strength_20=relative_strength_20,
        evidence_count=evidence_count,
    )
    return action_label


def evaluate_shadow_models(
    model_version: str | None = None,
    feature_version: str | None = None,
    label_version: str | None = None,
) -> dict:
    final_model_version = model_version or f"{settings.default_model_version}_logreg_v1"
    final_feature_version = feature_version or settings.default_feature_version
    final_label_version = label_version or settings.default_label_version

    artifact_path = settings.artifact_dir / "models" / f"{final_model_version}.json"
    if not artifact_path.exists():
        raise RuntimeError(f"未找到训练模型制品: {artifact_path}")
    artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
    split_date = date.fromisoformat(artifact["split_date"])

    rows = _build_training_rows(final_feature_version, final_label_version)
    valid_rows = [row for row in rows if row["trade_date"] >= split_date]
    if len(valid_rows) < 20:
        raise RuntimeError("验证集样本不足，无法执行 shadow evaluation")

    evaluation: dict[str, dict] = {}
    for target_label, probability_key in MODEL_TARGETS:
        target_valid_rows = [row for row in valid_rows if row.get(target_label) is not None]
        if len(target_valid_rows) < 20:
            continue

        labels = np.array([int(row[target_label]) for row in target_valid_rows], dtype=np.int32)
        trained_probs = np.array(
            [_compute_trained_probabilities(row, artifact)[probability_key] for row in target_valid_rows],
            dtype=np.float64,
        )
        baseline_probs = np.array(
            [_compute_baseline_probabilities(row)[probability_key] for row in target_valid_rows],
            dtype=np.float64,
        )
        trained_threshold = float(artifact["target_models"].get(target_label, {}).get("decision_threshold", 0.5))
        baseline_threshold, _ = _choose_threshold(baseline_probs, labels)
        trained_metrics = _compute_binary_metrics(trained_probs, labels, trained_threshold)
        baseline_metrics = _compute_binary_metrics(baseline_probs, labels, baseline_threshold)
        evaluation[target_label] = {
            "trained": trained_metrics,
            "baseline": baseline_metrics,
            "delta_trained_minus_baseline": {
                key: round(trained_metrics[key] - baseline_metrics[key], 6)
                for key in ("accuracy", "precision", "recall_pos", "recall_neg", "balanced_accuracy", "brier_score")
            },
        }

    latest_per_security: dict[str, dict] = {}
    for row in sorted(rows, key=lambda item: (item["trade_date"], item["security_code"])):
        latest_per_security[row["security_code"]] = row

    baseline_action_summary: dict[str, int] = {}
    trained_action_summary: dict[str, int] = {}
    for row in latest_per_security.values():
        baseline_probs = _compute_baseline_probabilities(row)
        trained_probs = _compute_trained_probabilities(row, artifact)
        baseline_action = _compute_baseline_latest_action(row, baseline_probs)
        trained_action = _compute_trained_latest_action(row, trained_probs, artifact)
        baseline_action_summary[baseline_action] = baseline_action_summary.get(baseline_action, 0) + 1
        trained_action_summary[trained_action] = trained_action_summary.get(trained_action, 0) + 1

    report = {
        "model_version": final_model_version,
        "feature_version": final_feature_version,
        "label_version": final_label_version,
        "split_date": split_date.isoformat(),
        "valid_row_count": len(valid_rows),
        "target_evaluation": evaluation,
        "latest_action_summary": {
            "baseline": baseline_action_summary,
            "trained": trained_action_summary,
        },
    }

    evaluation_dir = settings.artifact_dir / "evaluations"
    evaluation_dir.mkdir(parents=True, exist_ok=True)
    report_path = evaluation_dir / f"shadow_eval_{final_model_version}.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    report["artifact_path"] = str(report_path)
    return report

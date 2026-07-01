from __future__ import annotations

import json
import math
from datetime import date
from pathlib import Path

import numpy as np
from sqlalchemy import desc, select

from services.forecast.baseline import _clip, _relative_volatility
from services.forecast.registry import upsert_model_registry
from shared.config import settings
from shared.db.models import FeatureSnapshot, LabelSnapshot, ModelRegistry, PredictionRecord
from shared.db.session import SessionLocal

MODEL_TARGETS = [
    ("y_up_5", "p_up_5"),
    ("y_up_20", "p_up_20"),
    ("y_up_60", "p_up_60"),
]

FEATURE_COLUMNS = [
    "momentum_5",
    "momentum_10",
    "momentum_20",
    "relative_strength_5",
    "relative_strength_20",
    "relative_volatility_5",
    "return_volatility_5",
    "avg_volume_log_5",
    "volume_ratio_5_20",
    "amount_ratio_5_20",
    "intraday_range_5",
    "close_to_high_20",
    "close_to_low_20",
    "evidence_count_30d",
    "net_sentiment_30d",
    "positive_ratio_30d",
    "weighted_sentiment_30d",
    "evidence_recency_score",
    "peer_momentum_20_avg",
    "peer_relative_strength_20_avg",
    "peer_positive_ratio_20",
    "sector_theme_hit_count_30d",
    "supply_chain_hit_count_30d",
    "opposing_hit_count_30d",
    "macro_hit_count_30d",
    "research_layer_coverage_30d",
    "cross_layer_support_score_30d",
    "pool_momentum_20_avg",
    "pool_positive_ratio_20",
    "pool_heat_score_20",
    "sector_momentum_20_avg",
    "sector_relative_strength_20_avg",
    "sector_positive_ratio_20",
    "sector_heat_score_20",
    "theme_momentum_20_avg",
    "theme_relative_strength_20_avg",
    "theme_positive_ratio_20_avg",
    "theme_heat_score_20_avg",
    "macro_momentum_20_avg",
    "macro_relative_strength_20_avg",
    "macro_positive_ratio_20_avg",
    "macro_heat_score_20_avg",
    "market_risk",
    "liquidity_score",
    "breadth_score",
    "style_score",
]


def _sigmoid_array(values: np.ndarray) -> np.ndarray:
    clipped = np.clip(values, -35, 35)
    return 1.0 / (1.0 + np.exp(-clipped))


def _safe_float(value, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _logit(value: float, eps: float = 1e-6) -> float:
    clipped = min(max(value, eps), 1.0 - eps)
    return math.log(clipped / (1.0 - clipped))


def _apply_probability_offset(probability: float, offset: float) -> float:
    return _clip(1.0 / (1.0 + math.exp(-(_logit(probability) + offset))))


def _choose_threshold(probs: np.ndarray, labels: np.ndarray) -> tuple[float, dict]:
    best_threshold = 0.5
    best_score = -1.0
    best_metrics: dict[str, float] = {}
    for threshold in np.linspace(0.45, 0.85, 17):
        preds = (probs >= threshold).astype(int)
        tp = int(np.sum((preds == 1) & (labels == 1)))
        tn = int(np.sum((preds == 0) & (labels == 0)))
        fp = int(np.sum((preds == 1) & (labels == 0)))
        fn = int(np.sum((preds == 0) & (labels == 1)))
        recall_pos = tp / max(tp + fn, 1)
        recall_neg = tn / max(tn + fp, 1)
        precision = tp / max(tp + fp, 1)
        balanced_accuracy = (recall_pos + recall_neg) / 2
        score = balanced_accuracy * 0.75 + min(recall_pos, recall_neg) * 0.15 + precision * 0.10
        if score > best_score:
            best_score = score
            best_threshold = float(threshold)
            best_metrics = {
                "balanced_accuracy": float(balanced_accuracy),
                "precision": float(precision),
                "recall_pos": float(recall_pos),
                "recall_neg": float(recall_neg),
            }
    return best_threshold, best_metrics


def _build_trained_action(
    *,
    p20: float,
    p60: float,
    threshold20: float,
    threshold60: float,
    risk: float,
    uncertainty: float,
    relative_strength_20: float,
    evidence_count: float,
) -> tuple[str, str]:
    if uncertainty > 0.74:
        return "WATCH", "模型信号分歧偏大，建议继续观察"

    score = 0
    if p20 >= threshold20 + 0.10:
        score += 3
    elif p20 >= threshold20 + 0.04:
        score += 2
    elif p20 >= threshold20:
        score += 1
    elif p20 <= threshold20 - 0.10:
        score -= 3
    elif p20 <= threshold20 - 0.04:
        score -= 2
    elif p20 <= threshold20:
        score -= 1

    if p60 >= threshold60 + 0.10:
        score += 3
    elif p60 >= threshold60 + 0.04:
        score += 2
    elif p60 >= threshold60:
        score += 1
    elif p60 <= threshold60 - 0.10:
        score -= 3
    elif p60 <= threshold60 - 0.04:
        score -= 2
    elif p60 <= threshold60:
        score -= 1

    if relative_strength_20 >= 0.04:
        score += 1
    elif relative_strength_20 <= -0.04:
        score -= 1

    if evidence_count >= 2:
        score += 1

    if risk >= 0.72:
        score -= 2
    elif risk >= 0.60:
        score -= 1
    elif risk <= 0.38:
        score += 1

    if score >= 6:
        return "BUY", "训练模型给出较强中期上行信号"
    if score >= 4:
        return "ADD", "训练模型偏多，可考虑逢低加仓"
    if score >= 2:
        return "HOLD", "训练模型维持中性偏多判断"
    if score <= -6:
        return "SELL", "训练模型认为中期走弱概率较高"
    if score <= -3:
        return "REDUCE", "训练模型偏弱，建议控制仓位"
    return "WATCH", "训练模型暂无足够强的方向性优势"


def _extract_feature_row(feature_row: FeatureSnapshot) -> dict[str, float]:
    price = feature_row.price_volume_json or {}
    event = feature_row.event_json or {}
    regime = feature_row.market_regime_json or {}

    close_price = _safe_float(price.get("close"))
    volatility_5 = _safe_float(price.get("volatility_5"))
    positive_count = _safe_float(event.get("positive_count_30d"))
    negative_count = _safe_float(event.get("negative_count_30d"))
    evidence_count = _safe_float(event.get("evidence_count_30d"))

    return {
        "momentum_5": _safe_float(price.get("momentum_5")),
        "momentum_10": _safe_float(price.get("momentum_10")),
        "momentum_20": _safe_float(price.get("momentum_20")),
        "relative_strength_5": _safe_float(price.get("relative_strength_5")),
        "relative_strength_20": _safe_float(price.get("relative_strength_20")),
        "relative_volatility_5": _relative_volatility(volatility_5, close_price),
        "return_volatility_5": _safe_float(price.get("return_volatility_5")),
        "avg_volume_log_5": math.log1p(max(_safe_float(price.get("avg_volume_5")), 0.0)),
        "volume_ratio_5_20": _safe_float(price.get("volume_ratio_5_20"), 1.0) - 1.0,
        "amount_ratio_5_20": _safe_float(price.get("amount_ratio_5_20"), 1.0) - 1.0,
        "intraday_range_5": _safe_float(price.get("intraday_range_5")),
        "close_to_high_20": _safe_float(price.get("close_to_high_20")),
        "close_to_low_20": _safe_float(price.get("close_to_low_20")),
        "evidence_count_30d": evidence_count,
        "net_sentiment_30d": _safe_float(event.get("net_sentiment_30d")),
        "positive_ratio_30d": _safe_float(event.get("positive_ratio_30d")) if evidence_count > 0 else 0.0,
        "weighted_sentiment_30d": _safe_float(event.get("weighted_sentiment_30d")),
        "evidence_recency_score": 1.0 / (1.0 + max(_safe_float(event.get("evidence_recency_days"), 30.0), 0.0)),
        "peer_momentum_20_avg": _safe_float(event.get("peer_momentum_20_avg")),
        "peer_relative_strength_20_avg": _safe_float(event.get("peer_relative_strength_20_avg")),
        "peer_positive_ratio_20": _safe_float(event.get("peer_positive_ratio_20")),
        "sector_theme_hit_count_30d": _safe_float(event.get("sector_theme_hit_count_30d")),
        "supply_chain_hit_count_30d": _safe_float(event.get("supply_chain_hit_count_30d")),
        "opposing_hit_count_30d": _safe_float(event.get("opposing_hit_count_30d")),
        "macro_hit_count_30d": _safe_float(event.get("macro_hit_count_30d")),
        "research_layer_coverage_30d": _safe_float(event.get("research_layer_coverage_30d")),
        "cross_layer_support_score_30d": _safe_float(event.get("cross_layer_support_score_30d")),
        "pool_momentum_20_avg": _safe_float(event.get("pool_momentum_20_avg")),
        "pool_positive_ratio_20": _safe_float(event.get("pool_positive_ratio_20")),
        "pool_heat_score_20": _safe_float(event.get("pool_heat_score_20")),
        "sector_momentum_20_avg": _safe_float(event.get("sector_momentum_20_avg")),
        "sector_relative_strength_20_avg": _safe_float(event.get("sector_relative_strength_20_avg")),
        "sector_positive_ratio_20": _safe_float(event.get("sector_positive_ratio_20")),
        "sector_heat_score_20": _safe_float(event.get("sector_heat_score_20")),
        "theme_momentum_20_avg": _safe_float(event.get("theme_momentum_20_avg")),
        "theme_relative_strength_20_avg": _safe_float(event.get("theme_relative_strength_20_avg")),
        "theme_positive_ratio_20_avg": _safe_float(event.get("theme_positive_ratio_20_avg")),
        "theme_heat_score_20_avg": _safe_float(event.get("theme_heat_score_20_avg")),
        "macro_momentum_20_avg": _safe_float(event.get("macro_momentum_20_avg")),
        "macro_relative_strength_20_avg": _safe_float(event.get("macro_relative_strength_20_avg")),
        "macro_positive_ratio_20_avg": _safe_float(event.get("macro_positive_ratio_20_avg")),
        "macro_heat_score_20_avg": _safe_float(event.get("macro_heat_score_20_avg")),
        "market_risk": _safe_float(regime.get("risk_score"), 0.5),
        "liquidity_score": _safe_float(regime.get("liquidity_score"), 0.5),
        "breadth_score": _safe_float(regime.get("breadth_score"), 0.5),
        "style_score": _safe_float(regime.get("style_score"), 0.5),
    }


def _build_training_rows(
    feature_version: str,
    label_version: str,
) -> list[dict]:
    with SessionLocal() as session:
        feature_rows = list(
            session.scalars(
                select(FeatureSnapshot)
                .where(FeatureSnapshot.feature_version == feature_version)
                .order_by(FeatureSnapshot.trade_date.asc(), FeatureSnapshot.security_code.asc())
            ).all()
        )
        label_rows = list(
            session.scalars(
                select(LabelSnapshot)
                .where(LabelSnapshot.label_version == label_version)
                .order_by(LabelSnapshot.trade_date.asc(), LabelSnapshot.security_code.asc())
            ).all()
        )

    label_map = {
        (row.security_code, row.trade_date): row
        for row in label_rows
    }
    dataset_rows: list[dict] = []
    for feature_row in feature_rows:
        label_row = label_map.get((feature_row.security_code, feature_row.trade_date))
        if label_row is None:
            continue
        feature_payload = _extract_feature_row(feature_row)
        dataset_rows.append(
            {
                "security_code": feature_row.security_code,
                "trade_date": feature_row.trade_date,
                **feature_payload,
                "y_up_5": label_row.y_up_5,
                "y_up_20": label_row.y_up_20,
                "y_up_60": label_row.y_up_60,
            }
        )
    return dataset_rows


def export_training_dataset(
    feature_version: str | None = None,
    label_version: str | None = None,
    export_name: str | None = None,
) -> dict:
    final_feature_version = feature_version or settings.default_feature_version
    final_label_version = label_version or settings.default_label_version
    rows = _build_training_rows(final_feature_version, final_label_version)

    export_dir = settings.artifact_dir / "datasets"
    export_dir.mkdir(parents=True, exist_ok=True)
    export_path = export_dir / (
        export_name
        or f"train_dataset_{final_feature_version}_{final_label_version}.json"
    )
    export_path.write_text(json.dumps(rows, ensure_ascii=False, default=str), encoding="utf-8")

    return {
        "feature_version": final_feature_version,
        "label_version": final_label_version,
        "row_count": len(rows),
        "artifact_path": str(export_path),
    }


def _fit_binary_logistic(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_valid: np.ndarray,
    y_valid: np.ndarray,
    iterations: int = 400,
    learning_rate: float = 0.08,
    l2: float = 0.0005,
) -> dict:
    weights = np.zeros(x_train.shape[1], dtype=np.float64)
    bias = 0.0

    for _ in range(iterations):
        logits = x_train @ weights + bias
        preds = _sigmoid_array(logits)
        errors = preds - y_train
        grad_w = (x_train.T @ errors) / len(x_train) + l2 * weights
        grad_b = float(np.mean(errors))
        weights -= learning_rate * grad_w
        bias -= learning_rate * grad_b

    train_probs = _sigmoid_array(x_train @ weights + bias)
    valid_probs = _sigmoid_array(x_valid @ weights + bias)
    train_positive_rate = float(np.mean(y_train))
    valid_positive_rate = float(np.mean(y_valid))
    calibration_offset = _logit(valid_positive_rate) - _logit(float(np.mean(valid_probs)))
    calibrated_valid_probs = np.array(
        [_apply_probability_offset(float(prob), calibration_offset) for prob in valid_probs],
        dtype=np.float64,
    )
    decision_threshold, threshold_metrics = _choose_threshold(calibrated_valid_probs, y_valid)
    valid_preds = (calibrated_valid_probs >= decision_threshold).astype(int)

    accuracy = float(np.mean(valid_preds == y_valid))
    precision = float(np.sum((valid_preds == 1) & (y_valid == 1)) / max(np.sum(valid_preds == 1), 1))
    recall = float(np.sum((valid_preds == 1) & (y_valid == 1)) / max(np.sum(y_valid == 1), 1))
    brier = float(np.mean((calibrated_valid_probs - y_valid) ** 2))

    return {
        "weights": weights.tolist(),
        "bias": bias,
        "calibration_offset": calibration_offset,
        "decision_threshold": decision_threshold,
        "metrics": {
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "brier_score": brier,
            "train_positive_rate": train_positive_rate,
            "valid_positive_rate": valid_positive_rate,
            "mean_raw_valid_prob": float(np.mean(valid_probs)),
            "mean_calibrated_valid_prob": float(np.mean(calibrated_valid_probs)),
            "train_count": int(len(y_train)),
            "valid_count": int(len(y_valid)),
            **threshold_metrics,
        },
    }


def train_logistic_models(
    model_version: str | None = None,
    feature_version: str | None = None,
    label_version: str | None = None,
) -> dict:
    final_model_version = model_version or f"{settings.default_model_version}_logreg_v1"
    final_feature_version = feature_version or settings.default_feature_version
    final_label_version = label_version or settings.default_label_version

    rows = _build_training_rows(final_feature_version, final_label_version)
    filtered_rows = [row for row in rows if row["y_up_20"] is not None]
    if len(filtered_rows) < 200:
        raise RuntimeError("可训练样本不足，至少需要 200 条带标签样本")

    unique_dates = sorted({row["trade_date"] for row in filtered_rows})
    split_index = max(1, int(len(unique_dates) * 0.8))
    split_date = unique_dates[min(split_index, len(unique_dates) - 1)]

    train_rows = [row for row in filtered_rows if row["trade_date"] < split_date]
    valid_rows = [row for row in filtered_rows if row["trade_date"] >= split_date]
    if len(train_rows) < 100 or len(valid_rows) < 20:
        raise RuntimeError("训练集或验证集样本不足，无法训练逻辑回归模型")

    x_train_raw = np.array([[row[column] for column in FEATURE_COLUMNS] for row in train_rows], dtype=np.float64)
    x_valid_raw = np.array([[row[column] for column in FEATURE_COLUMNS] for row in valid_rows], dtype=np.float64)
    feature_means = x_train_raw.mean(axis=0)
    feature_stds = x_train_raw.std(axis=0)
    feature_stds = np.where(feature_stds == 0, 1.0, feature_stds)
    x_train = (x_train_raw - feature_means) / feature_stds
    x_valid = (x_valid_raw - feature_means) / feature_stds

    target_models: dict[str, dict] = {}
    target_metrics: dict[str, dict] = {}
    for target_label, _ in MODEL_TARGETS:
        train_target_rows = [row for row in train_rows if row[target_label] is not None]
        valid_target_rows = [row for row in valid_rows if row[target_label] is not None]
        if len(train_target_rows) < 100 or len(valid_target_rows) < 20:
            continue

        train_indices = [index for index, row in enumerate(train_rows) if row[target_label] is not None]
        valid_indices = [index for index, row in enumerate(valid_rows) if row[target_label] is not None]
        y_train = np.array([train_rows[index][target_label] for index in train_indices], dtype=np.float64)
        y_valid = np.array([valid_rows[index][target_label] for index in valid_indices], dtype=np.float64)
        fit_result = _fit_binary_logistic(
            x_train=x_train[train_indices],
            y_train=y_train,
            x_valid=x_valid[valid_indices],
            y_valid=y_valid,
        )
        target_models[target_label] = {
            "weights": fit_result["weights"],
            "bias": fit_result["bias"],
            "calibration_offset": fit_result["calibration_offset"],
            "decision_threshold": fit_result["decision_threshold"],
        }
        target_metrics[target_label] = fit_result["metrics"]

    if "y_up_20" not in target_models:
        raise RuntimeError("20日上涨标签可用样本不足，无法训练核心模型")

    artifact_dir = settings.artifact_dir / "models"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = artifact_dir / f"{final_model_version}.json"
    artifact_payload = {
        "model_version": final_model_version,
        "model_type": "logistic_regression_numpy",
        "feature_version": final_feature_version,
        "label_version": final_label_version,
        "feature_columns": FEATURE_COLUMNS,
        "feature_means": feature_means.tolist(),
        "feature_stds": feature_stds.tolist(),
        "target_models": target_models,
        "split_date": split_date.isoformat(),
    }
    artifact_path.write_text(json.dumps(artifact_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    with SessionLocal() as session:
        upsert_model_registry(
            session,
            model_name=final_model_version,
            model_type="logistic_regression_numpy",
            task_name="prediction",
            feature_version=final_feature_version,
            label_version=final_label_version,
            train_range=f"before:{split_date.isoformat()}",
            valid_metrics_json=target_metrics,
            artifact_path=str(artifact_path),
            status="STAGING",
        )
        session.commit()

    return {
        "model_version": final_model_version,
        "artifact_path": str(artifact_path),
        "feature_version": final_feature_version,
        "label_version": final_label_version,
        "train_count": len(train_rows),
        "valid_count": len(valid_rows),
        "metrics": target_metrics,
    }


def _load_model_artifact(model_version: str) -> dict:
    with SessionLocal() as session:
        registry = session.scalar(select(ModelRegistry).where(ModelRegistry.model_name == model_version))
    if registry is None or not registry.artifact_path:
        raise RuntimeError(f"未找到模型 {model_version} 的制品文件")
    artifact_path = Path(registry.artifact_path)
    if not artifact_path.exists():
        raise RuntimeError(f"模型制品不存在: {artifact_path}")
    return json.loads(artifact_path.read_text(encoding="utf-8"))


def build_trained_predictions(
    model_version: str | None = None,
    feature_version: str | None = None,
) -> dict:
    final_model_version = model_version or f"{settings.default_model_version}_logreg_v1"
    artifact = _load_model_artifact(final_model_version)
    final_feature_version = feature_version or artifact.get("feature_version") or settings.default_feature_version
    feature_means = np.array(artifact["feature_means"], dtype=np.float64)
    feature_stds = np.array(artifact["feature_stds"], dtype=np.float64)
    target_models = artifact["target_models"]

    threshold_20 = float(target_models.get("y_up_20", {}).get("decision_threshold", 0.5))
    threshold_60 = float(target_models.get("y_up_60", {}).get("decision_threshold", 0.5))

    with SessionLocal() as session:
        latest_rows = list(
            session.scalars(
                select(FeatureSnapshot)
                .where(FeatureSnapshot.feature_version == final_feature_version)
                .order_by(FeatureSnapshot.security_code, desc(FeatureSnapshot.trade_date))
            ).all()
        )
        latest_per_security: dict[str, FeatureSnapshot] = {}
        for row in latest_rows:
            latest_per_security.setdefault(row.security_code, row)

        inserted = 0
        updated = 0
        for security_code, feature_row in latest_per_security.items():
            feature_payload = _extract_feature_row(feature_row)
            x_raw = np.array([feature_payload[column] for column in FEATURE_COLUMNS], dtype=np.float64)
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
                probability = _apply_probability_offset(raw_probability, calibration_offset)
                probabilities[probability_key] = _clip(probability)

            p_up_5 = probabilities["p_up_5"]
            p_up_20 = probabilities["p_up_20"]
            p_up_60 = probabilities["p_up_60"]
            market_risk = feature_payload["market_risk"]
            liquidity_score = feature_payload["liquidity_score"]
            relative_volatility = feature_payload["relative_volatility_5"]
            momentum_5 = feature_payload["momentum_5"]
            momentum_20 = feature_payload["momentum_20"]
            evidence_count = feature_payload["evidence_count_30d"]
            net_sentiment = feature_payload["net_sentiment_30d"]

            p_excess_20 = _clip(p_up_20 - market_risk * 0.10 + liquidity_score * 0.05)
            p_excess_60 = _clip(p_up_60 - market_risk * 0.08 + liquidity_score * 0.08)
            risk_score = _clip(
                0.22
                + market_risk * 0.35
                + relative_volatility * 1.55
                + max(feature_payload["return_volatility_5"], 0.0) * 0.35
                + max(-momentum_5, 0.0) * 0.35
                + max(-momentum_20, 0.0) * 0.45
                - max(p_up_20 - 0.5, 0.0) * 0.30
                - liquidity_score * 0.12
            )
            uncertainty_score = _clip(
                0.18
                + abs(p_up_5 - p_up_20) * 0.45
                + abs(p_up_20 - p_up_60) * 0.30
                + (0.06 if evidence_count == 0 else 0.0)
                + (0.04 if abs(feature_payload["relative_strength_20"]) < 0.01 else 0.0)
            )
            signal_p20 = _clip(0.5 + (p_up_20 - threshold_20) * 1.8)
            signal_p60 = _clip(0.5 + (p_up_60 - threshold_60) * 1.6)
            action_label, reason_summary = _build_trained_action(
                p20=p_up_20,
                p60=p_up_60,
                threshold20=threshold_20,
                threshold60=threshold_60,
                risk=risk_score,
                uncertainty=uncertainty_score,
                relative_strength_20=feature_payload["relative_strength_20"],
                evidence_count=evidence_count,
            )

            payload = {
                "p_up_5": p_up_5,
                "p_up_20": p_up_20,
                "p_up_60": p_up_60,
                "p_excess_20": p_excess_20,
                "p_excess_60": p_excess_60,
                "risk_score": risk_score,
                "uncertainty_score": uncertainty_score,
                "action_label": action_label,
                "reason_summary": reason_summary,
                "action_reason_json": {
                    "trainer": "logistic_regression_numpy",
                    "feature_payload": feature_payload,
                    "artifact_model_version": final_model_version,
                    "threshold_20": threshold_20,
                    "threshold_60": threshold_60,
                    "signal_p20": signal_p20,
                    "signal_p60": signal_p60,
                    "net_sentiment_30d": net_sentiment,
                },
                "feature_version": final_feature_version,
                "evidence_version": "rule_v1",
            }
            existing = session.scalar(
                select(PredictionRecord).where(
                    PredictionRecord.security_code == security_code,
                    PredictionRecord.predict_date == feature_row.trade_date,
                    PredictionRecord.model_version == final_model_version,
                )
            )
            if existing is None:
                session.add(
                    PredictionRecord(
                        security_code=security_code,
                        predict_date=feature_row.trade_date,
                        model_version=final_model_version,
                        **payload,
                    )
                )
                inserted += 1
            else:
                for key, value in payload.items():
                    setattr(existing, key, value)
                updated += 1
        session.commit()

    return {
        "model_version": final_model_version,
        "feature_version": final_feature_version,
        "inserted": inserted,
        "updated": updated,
    }

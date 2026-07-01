from __future__ import annotations

import math
from datetime import date

from sqlalchemy import desc, select

from services.forecast.registry import activate_model_for_task, upsert_model_registry
from shared.config import settings
from shared.db.models import FeatureSnapshot, ModelRegistry, PredictionRecord
from shared.db.session import SessionLocal


def _sigmoid(value: float) -> float:
    return 1.0 / (1.0 + math.exp(-value))


def _clip(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def _relative_volatility(volatility: float, close_price: float) -> float:
    if close_price <= 0:
        return 0.0
    return _clip(volatility / close_price, 0.0, 1.0)


def _build_action(p20: float, p60: float, risk: float, uncertainty: float) -> tuple[str, str]:
    if uncertainty > 0.72:
        return "WATCH", "信号冲突较大，建议观察"
    if p20 >= 0.72 and p60 >= 0.66 and risk <= 0.40:
        return "BUY", "中短期共振偏强，风险可控"
    if p20 >= 0.64 and p60 >= 0.58 and risk <= 0.48:
        return "ADD", "20日信号偏强，可考虑补仓"
    if p20 >= 0.55 and p60 >= 0.50 and risk <= 0.60:
        return "HOLD", "整体维持中性偏多，建议持有"
    if p20 < 0.32 and p60 < 0.40 and risk >= 0.76:
        return "SELL", "短期走弱且风险偏高"
    if (p20 < 0.40 and p60 < 0.45 and risk >= 0.56) or risk > 0.70:
        return "REDUCE", "上行动能不足，建议减仓"
    if p20 < 0.48 or p60 < 0.50:
        return "WATCH", "走势偏弱但尚未形成强减仓信号"
    return "WATCH", "暂无高质量交易信号"


def register_baseline_model(
    model_version: str | None = None,
    feature_version: str | None = None,
    label_version: str | None = None,
) -> str:
    final_model_version = model_version or f"{settings.default_model_version}_baseline"
    final_feature_version = feature_version or settings.default_feature_version
    final_label_version = label_version or settings.default_label_version

    with SessionLocal() as session:
        upsert_model_registry(
            session,
            model_name=final_model_version,
            model_type="baseline_rule",
            task_name="prediction",
            feature_version=final_feature_version,
            label_version=final_label_version,
            train_range="rule_based",
            valid_metrics_json={"status": "bootstrap"},
            artifact_path=None,
            status="ACTIVE",
        )
        activate_model_for_task(session, task_name="prediction", model_name=final_model_version)
        session.commit()
    return final_model_version


def build_baseline_predictions(
    model_version: str | None = None,
    feature_version: str | None = None,
) -> dict:
    final_model_version = register_baseline_model(model_version=model_version, feature_version=feature_version)
    final_feature_version = feature_version or settings.default_feature_version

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
            price = feature_row.price_volume_json or {}
            event = feature_row.event_json or {}
            regime = feature_row.market_regime_json or {}

            close_price = float(price.get("close") or 0.0)
            momentum_5 = float(price.get("momentum_5") or 0.0)
            momentum_20 = float(price.get("momentum_20") or 0.0)
            volatility_5 = float(price.get("volatility_5") or 0.0)
            relative_volatility = _relative_volatility(volatility_5, close_price)
            net_sentiment = float(event.get("net_sentiment_30d") or 0.0)
            evidence_count = float(event.get("evidence_count_30d") or 0.0)
            peer_momentum_20_avg = float(event.get("peer_momentum_20_avg") or 0.0)
            peer_relative_strength_20_avg = float(event.get("peer_relative_strength_20_avg") or 0.0)
            peer_positive_ratio_20 = float(event.get("peer_positive_ratio_20") or 0.0)
            cross_layer_support = float(event.get("cross_layer_support_score_30d") or 0.0)
            opposing_pressure = float(event.get("weighted_opposing_score_30d") or 0.0)
            macro_support = float(event.get("weighted_macro_score_30d") or 0.0)
            layer_coverage = float(event.get("research_layer_coverage_30d") or 0.0)
            market_risk = float(regime.get("risk_score") or 0.5)
            liquidity_score = float(regime.get("liquidity_score") or 0.5)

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
            p_excess_20 = _clip(_sigmoid(signal_20 - market_risk * 0.6))
            p_excess_60 = _clip(_sigmoid(signal_60 - market_risk * 0.5))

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
                + abs(p_up_5 - p_up_20) * 0.55
                + abs(p_up_20 - p_up_60) * 0.35
                + min(abs(net_sentiment), 5.0) * 0.02
                + (0.05 if evidence_count == 0 else 0.0)
                + (0.03 if layer_coverage <= 1 else 0.0)
            )
            action_label, reason_summary = _build_action(p_up_20, p_up_60, risk_score, uncertainty_score)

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
                    "momentum_5": momentum_5,
                    "momentum_20": momentum_20,
                    "volatility_5": volatility_5,
                    "relative_volatility_5": relative_volatility,
                    "net_sentiment_30d": net_sentiment,
                    "evidence_count_30d": evidence_count,
                    "peer_momentum_20_avg": peer_momentum_20_avg,
                    "peer_relative_strength_20_avg": peer_relative_strength_20_avg,
                    "peer_positive_ratio_20": peer_positive_ratio_20,
                    "cross_layer_support_score_30d": cross_layer_support,
                    "weighted_opposing_score_30d": opposing_pressure,
                    "weighted_macro_score_30d": macro_support,
                    "research_layer_coverage_30d": layer_coverage,
                    "market_risk": market_risk,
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
    return {"model_version": final_model_version, "inserted": inserted, "updated": updated}

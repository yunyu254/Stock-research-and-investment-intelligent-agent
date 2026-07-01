from __future__ import annotations

from functools import lru_cache
from statistics import mean

from sqlalchemy import desc, func, select

from apps.api.app.services.security_service import load_pool
from shared.db.models import ModelRegistry, PredictionRecord
from shared.db.session import SessionLocal


ACTION_BONUS = {
    "BUY": 0.12,
    "ADD": 0.08,
    "HOLD": 0.03,
    "WATCH": 0.00,
    "REDUCE": -0.08,
    "SELL": -0.18,
}


def _reason_detail(row: PredictionRecord) -> dict:
    detail = row.action_reason_json or {}
    feature_payload = detail.get("feature_payload") if isinstance(detail.get("feature_payload"), dict) else {}
    merged = {**feature_payload, **detail}
    return merged


@lru_cache(maxsize=1)
def _security_name_map() -> dict[str, str]:
    return {item["security_code"]: item["security_name"] for item in load_pool()}


def _signal_lists(row: PredictionRecord) -> tuple[list[str], list[str]]:
    detail = _reason_detail(row)
    positive_signals: list[str] = []
    negative_signals: list[str] = []

    momentum_5 = float(detail.get("momentum_5") or 0.0)
    momentum_10 = float(detail.get("momentum_10") or 0.0)
    momentum_20 = float(detail.get("momentum_20") or 0.0)
    relative_volatility = float(detail.get("relative_volatility_5") or 0.0)
    relative_strength_20 = float(detail.get("relative_strength_20") or 0.0)
    volume_ratio_5_20 = float(detail.get("volume_ratio_5_20") or 0.0)
    net_sentiment = float(detail.get("net_sentiment_30d") or 0.0)
    evidence_count = float(detail.get("evidence_count_30d") or 0.0)
    market_risk = float(detail.get("market_risk") or 0.0)

    if momentum_20 >= 0.10:
        positive_signals.append("20日动量偏强")
    elif momentum_20 <= -0.08:
        negative_signals.append("20日动量明显走弱")

    if momentum_5 >= 0.04:
        positive_signals.append("5日动量继续抬升")
    elif momentum_5 <= -0.04:
        negative_signals.append("5日动量转弱")

    if momentum_10 >= 0.06:
        positive_signals.append("10日趋势保持向上")
    elif momentum_10 <= -0.06:
        negative_signals.append("10日趋势转弱")

    if relative_strength_20 >= 0.03:
        positive_signals.append("相对指数表现更强")
    elif relative_strength_20 <= -0.03:
        negative_signals.append("明显跑输基准指数")

    if relative_volatility <= 0.05:
        positive_signals.append("短期波动可控")
    elif relative_volatility >= 0.12:
        negative_signals.append("短期波动偏大")

    if volume_ratio_5_20 >= 0.20:
        positive_signals.append("量能较20日均值放大")
    elif volume_ratio_5_20 <= -0.15:
        negative_signals.append("量能较20日均值偏弱")

    if net_sentiment >= 1:
        positive_signals.append("近30日事件情绪偏正面")
    elif net_sentiment <= -1:
        negative_signals.append("近30日事件情绪偏负面")

    if evidence_count >= 2:
        positive_signals.append("近期有可跟踪事件催化")
    elif evidence_count == 0:
        negative_signals.append("近期缺少事件催化")

    if market_risk >= 0.65:
        negative_signals.append("市场环境偏谨慎")
    elif market_risk <= 0.35:
        positive_signals.append("市场环境相对友好")

    if not positive_signals:
        positive_signals.append("暂无明显正向共振")
    if not negative_signals:
        negative_signals.append("暂无显著负向扰动")
    return positive_signals[:3], negative_signals[:3]


def _explanation_summary(row: PredictionRecord) -> str:
    positive_signals, negative_signals = _signal_lists(row)
    if row.action_label in {"BUY", "ADD"}:
        return f"{row.reason_summary}；主要支撑：{'、'.join(positive_signals[:2])}"
    if row.action_label in {"REDUCE", "SELL"}:
        return f"{row.reason_summary}；主要压力：{'、'.join(negative_signals[:2])}"
    return f"{row.reason_summary}；当前多空因素交织，主要表现为{'、'.join((positive_signals + negative_signals)[:2])}"


def _latest_prediction_ids_subquery(active_only: bool = True):
    stmt = (
        select(
            PredictionRecord.id.label("prediction_id"),
            func.row_number()
            .over(
                partition_by=PredictionRecord.security_code,
                order_by=(
                    desc(PredictionRecord.predict_date),
                    desc(PredictionRecord.created_at),
                ),
            )
            .label("row_num"),
        )
    )
    if active_only:
        stmt = stmt.join(ModelRegistry, ModelRegistry.model_name == PredictionRecord.model_version).where(
            ModelRegistry.status == "ACTIVE"
        )
    return stmt.subquery()


def _ranking_score(row: PredictionRecord) -> float:
    raw_score = (
        0.42 * float(row.p_up_20 or 0.0)
        + 0.28 * float(row.p_up_60 or 0.0)
        + 0.18 * float(row.p_excess_20 or 0.0)
        + 0.12 * float(row.p_excess_60 or 0.0)
        - 0.28 * float(row.risk_score or 0.0)
        - 0.14 * float(row.uncertainty_score or 0.0)
        + ACTION_BONUS.get(row.action_label, 0.0)
    )
    return round(max(0.0, min(1.0, raw_score)) * 100, 2)


def _to_prediction_payload(row: PredictionRecord) -> dict:
    positive_signals, negative_signals = _signal_lists(row)
    return {
        "security_code": row.security_code,
        "security_name": _security_name_map().get(row.security_code),
        "predict_date": row.predict_date,
        "model_version": row.model_version,
        "p_up_5": row.p_up_5,
        "p_up_20": row.p_up_20,
        "p_up_60": row.p_up_60,
        "p_excess_20": row.p_excess_20,
        "p_excess_60": row.p_excess_60,
        "risk_score": row.risk_score,
        "uncertainty_score": row.uncertainty_score,
        "action_label": row.action_label,
        "reason_summary": row.reason_summary,
        "explanation_summary": _explanation_summary(row),
        "positive_signals": positive_signals,
        "negative_signals": negative_signals,
        "action_reason_json": row.action_reason_json,
        "feature_version": row.feature_version,
        "evidence_version": row.evidence_version,
        "created_at": row.created_at,
        "ranking_score": _ranking_score(row),
    }


def list_predictions(security_code: str, limit: int = 30, active_only: bool = True) -> list[dict]:
    with SessionLocal() as session:
        stmt = select(PredictionRecord).where(PredictionRecord.security_code == security_code)
        if active_only:
            stmt = stmt.join(ModelRegistry, ModelRegistry.model_name == PredictionRecord.model_version).where(
                ModelRegistry.status == "ACTIVE"
            )
        stmt = stmt.order_by(desc(PredictionRecord.predict_date), desc(PredictionRecord.created_at)).limit(limit)
        return [_to_prediction_payload(row) for row in session.scalars(stmt).all()]


def list_latest_predictions(limit: int = 100) -> list[dict]:
    with SessionLocal() as session:
        ranked_predictions = _latest_prediction_ids_subquery(active_only=True)
        stmt = (
            select(PredictionRecord)
            .join(ranked_predictions, ranked_predictions.c.prediction_id == PredictionRecord.id)
            .where(ranked_predictions.c.row_num == 1)
            .order_by(
                desc(PredictionRecord.predict_date),
                desc(PredictionRecord.p_up_20),
                PredictionRecord.security_code,
            )
        )
        rows = list(session.scalars(stmt).all())
        payload = [_to_prediction_payload(row) for row in rows]
        payload.sort(
            key=lambda item: (
                item["predict_date"],
                item["ranking_score"],
                item["p_up_20"] or 0.0,
            ),
            reverse=True,
        )
        return payload[:limit]


def list_focus_predictions(limit: int = 20) -> list[dict]:
    items = [
        item
        for item in list_latest_predictions(limit=500)
        if item["action_label"] not in {"SELL", "REDUCE"} and item["ranking_score"] >= 35
    ]
    for item in items:
        item["focus_bucket"] = "PRIORITY" if item["action_label"] in {"BUY", "ADD"} or item["ranking_score"] >= 60 else "WATCHLIST"
    items.sort(
        key=lambda item: (
            item["focus_bucket"] == "PRIORITY",
            item["ranking_score"],
            item["p_up_20"] or 0.0,
        ),
        reverse=True,
    )
    return items[:limit]


def list_prediction_leaderboard(limit: int = 10, ascending: bool = False) -> list[dict]:
    items = list_latest_predictions(limit=500)
    items.sort(
        key=lambda item: (
            item["ranking_score"],
            item["p_up_20"] or 0.0,
            -(item["risk_score"] or 0.0),
        ),
        reverse=not ascending,
    )
    return items[:limit]


def get_prediction_overview(top_limit: int = 10, bottom_limit: int = 10) -> dict:
    items = list_latest_predictions(limit=500)
    action_summary: dict[str, int] = {}
    for item in items:
        action_summary[item["action_label"]] = action_summary.get(item["action_label"], 0) + 1

    ranking_values = [float(item["ranking_score"] or 0.0) for item in items]
    p20_values = [float(item["p_up_20"] or 0.0) for item in items]
    risk_values = [float(item["risk_score"] or 0.0) for item in items]

    return {
        "count": len(items),
        "action_summary": action_summary,
        "avg_ranking_score": round(mean(ranking_values), 2) if ranking_values else 0.0,
        "avg_p_up_20": round(mean(p20_values), 4) if p20_values else 0.0,
        "avg_risk_score": round(mean(risk_values), 4) if risk_values else 0.0,
        "priority_count": sum(1 for item in items if item["action_label"] in {"BUY", "ADD"}),
        "positive_count": sum(1 for item in items if item["action_label"] in {"BUY", "ADD", "HOLD"}),
        "top_ranked": list_prediction_leaderboard(limit=top_limit, ascending=False),
        "bottom_ranked": list_prediction_leaderboard(limit=bottom_limit, ascending=True),
        "focus_top": list_focus_predictions(limit=min(top_limit, 20)),
    }

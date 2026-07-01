from __future__ import annotations

import json
import math
import uuid
from collections import defaultdict
from datetime import date, timedelta

from sqlalchemy import delete, select

from apps.api.app.services.research_context_service import load_research_profiles
from shared.config import settings
from shared.db.models import EvidenceItem, FeatureSnapshot, IndexDaily, LabelSnapshot, MarketDaily, MarketRegimeDaily
from shared.db.session import SessionLocal


def _to_float(value) -> float | None:
    if value is None:
        return None
    return float(value)


def _pct_return(current: float | None, previous: float | None) -> float | None:
    if current is None or previous in (None, 0):
        return None
    return (current / previous) - 1.0


def _window_volatility(values: list[float]) -> float | None:
    if len(values) < 2:
        return None
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / len(values)
    return math.sqrt(variance)


def _mean(values: list[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def _safe_ratio(numerator: float | None, denominator: float | None) -> float | None:
    if numerator is None or denominator in (None, 0):
        return None
    return numerator / denominator


def _keyword_hits(text: str, keywords: list[str]) -> list[str]:
    hits: list[str] = []
    for keyword in keywords:
        if keyword and keyword in text and keyword not in hits:
            hits.append(keyword)
    return hits


def _rolling_weight(trade_date: date, publish_date: date) -> float:
    return 1.0 / (1.0 + max((trade_date - publish_date).days, 0) / 7.0)


def _evidence_text(item: EvidenceItem) -> str:
    parts = [item.event_type or "", item.event_subtype or "", item.evidence_span or ""]
    if item.fact_json:
        try:
            parts.append(json.dumps(item.fact_json, ensure_ascii=False))
        except TypeError:
            parts.append(str(item.fact_json))
    return "\n".join(part for part in parts if part)


def _summarize_group_entries(entries: list[tuple[str, dict]], self_code: str) -> dict:
    filtered_states = [state for code, state in entries if code != self_code]
    if not filtered_states:
        return {
            "member_count": 0,
            "momentum_20_avg": None,
            "relative_strength_20_avg": None,
            "positive_ratio_20": 0.0,
            "dispersion_20": None,
            "heat_score_20": 0.0,
        }

    momentums = [state["momentum_20"] for state in filtered_states if state.get("momentum_20") is not None]
    relative_strengths = [
        state["relative_strength_20"] for state in filtered_states if state.get("relative_strength_20") is not None
    ]
    positive_ratio = (
        sum(1 for state in filtered_states if (state.get("momentum_20") or 0.0) > 0) / len(filtered_states)
    )
    momentum_avg = _mean(momentums)
    relative_strength_avg = _mean(relative_strengths)
    dispersion_20 = _window_volatility(momentums) if len(momentums) >= 2 else None
    heat_score_20 = (
        (momentum_avg or 0.0) * 2.5
        + (relative_strength_avg or 0.0) * 1.2
        + positive_ratio
    )
    return {
        "member_count": len(filtered_states),
        "momentum_20_avg": momentum_avg,
        "relative_strength_20_avg": relative_strength_avg,
        "positive_ratio_20": positive_ratio,
        "dispersion_20": dispersion_20,
        "heat_score_20": heat_score_20,
    }


def _combine_group_summaries(summaries: list[dict]) -> dict:
    valid = [item for item in summaries if item.get("member_count", 0) > 0]
    if not valid:
        return {
            "group_count": 0,
            "member_count_avg": 0.0,
            "momentum_20_avg": None,
            "relative_strength_20_avg": None,
            "positive_ratio_20_avg": 0.0,
            "dispersion_20_avg": None,
            "heat_score_20_avg": 0.0,
        }
    return {
        "group_count": len(valid),
        "member_count_avg": _mean([float(item["member_count"]) for item in valid]) or 0.0,
        "momentum_20_avg": _mean(
            [item["momentum_20_avg"] for item in valid if item.get("momentum_20_avg") is not None]
        ),
        "relative_strength_20_avg": _mean(
            [item["relative_strength_20_avg"] for item in valid if item.get("relative_strength_20_avg") is not None]
        ),
        "positive_ratio_20_avg": _mean([item["positive_ratio_20"] for item in valid]) or 0.0,
        "dispersion_20_avg": _mean(
            [item["dispersion_20"] for item in valid if item.get("dispersion_20") is not None]
        ),
        "heat_score_20_avg": _mean([item["heat_score_20"] for item in valid]) or 0.0,
    }


def build_market_regime(feature_version: str | None = None) -> dict:
    version = feature_version or settings.default_feature_version
    with SessionLocal() as session:
        rows = list(
            session.scalars(
                select(IndexDaily)
                .where(IndexDaily.index_code == "000001")
                .order_by(IndexDaily.trade_date.asc())
            ).all()
        )
        if not rows:
            return {"version": version, "inserted": 0}

        session.execute(delete(MarketRegimeDaily))
        inserted = 0
        closes: list[float] = []
        for row in rows:
            close = _to_float(row.close)
            if close is None:
                continue
            closes.append(close)
            last_5 = closes[-5:]
            momentum_5 = _pct_return(last_5[-1], last_5[0]) if len(last_5) >= 2 else None
            volatility_5 = _window_volatility(last_5)

            regime_type = "ROTATION"
            risk_score = 0.5
            liquidity_score = 0.5
            breadth_score = 0.5
            style_score = 0.5
            summary = "指数数据不足"

            if momentum_5 is not None:
                if momentum_5 > 0.02:
                    regime_type = "RISK_ON"
                    risk_score = 0.2
                elif momentum_5 < -0.02:
                    regime_type = "RISK_OFF"
                    risk_score = 0.8
                else:
                    regime_type = "ROTATION"
                    risk_score = 0.5
                liquidity_score = max(0.0, min(1.0, 0.5 + momentum_5 * 5))
                breadth_score = liquidity_score
                style_score = 0.5 if volatility_5 is None else max(0.0, min(1.0, 1 - volatility_5 / 100))
                summary = f"5日动量={momentum_5:.4f}"

            session.add(
                MarketRegimeDaily(
                    trade_date=row.trade_date,
                    regime_type=regime_type,
                    risk_score=risk_score,
                    breadth_score=breadth_score,
                    liquidity_score=liquidity_score,
                    style_score=style_score,
                    summary=summary,
                )
            )
            inserted += 1
        session.commit()
    return {"version": version, "inserted": inserted}


def build_label_snapshots(label_version: str | None = None) -> dict:
    version = label_version or settings.default_label_version
    with SessionLocal() as session:
        rows = list(session.scalars(select(MarketDaily).order_by(MarketDaily.security_code, MarketDaily.trade_date)).all())
        if not rows:
            return {"version": version, "inserted": 0}

        by_security: dict[str, list[MarketDaily]] = defaultdict(list)
        benchmark = {
            row.trade_date: _to_float(row.close)
            for row in session.scalars(
                select(IndexDaily).where(IndexDaily.index_code == "000001").order_by(IndexDaily.trade_date)
            ).all()
        }
        for row in rows:
            by_security[row.security_code].append(row)

        inserted = 0
        for security_code, series in by_security.items():
            for index, row in enumerate(series):
                close = _to_float(row.close)
                if close in (None, 0):
                    continue

                def future_return(offset: int) -> float | None:
                    future_index = index + offset
                    if future_index >= len(series):
                        return None
                    return _pct_return(_to_float(series[future_index].close), close)

                def max_drawdown(offset: int) -> float | None:
                    future_slice = series[index + 1 : index + offset + 1]
                    if not future_slice:
                        return None
                    lows = [_to_float(item.low) or _to_float(item.close) for item in future_slice]
                    lows = [item for item in lows if item is not None]
                    if not lows:
                        return None
                    return min((low / close) - 1.0 for low in lows)

                ret_5 = future_return(5)
                ret_20 = future_return(20)
                ret_60 = future_return(60)

                benchmark_20 = benchmark.get(series[index + 20].trade_date) if index + 20 < len(series) else None
                benchmark_60 = benchmark.get(series[index + 60].trade_date) if index + 60 < len(series) else None
                benchmark_now = benchmark.get(row.trade_date)
                benchmark_ret_20 = _pct_return(benchmark_20, benchmark_now)
                benchmark_ret_60 = _pct_return(benchmark_60, benchmark_now)

                existing = session.scalar(
                    select(LabelSnapshot).where(
                        LabelSnapshot.security_code == security_code,
                        LabelSnapshot.trade_date == row.trade_date,
                        LabelSnapshot.label_version == version,
                    )
                )
                payload = {
                    "y_up_5": int(ret_5 > 0) if ret_5 is not None else None,
                    "y_up_20": int(ret_20 > 0) if ret_20 is not None else None,
                    "y_up_60": int(ret_60 > 0) if ret_60 is not None else None,
                    "y_excess_20": int(ret_20 > benchmark_ret_20) if ret_20 is not None and benchmark_ret_20 is not None else None,
                    "y_excess_60": int(ret_60 > benchmark_ret_60) if ret_60 is not None and benchmark_ret_60 is not None else None,
                    "y_drawdown_20": int((max_drawdown(20) or 0) < -0.1) if max_drawdown(20) is not None else None,
                    "y_drawdown_60": int((max_drawdown(60) or 0) < -0.15) if max_drawdown(60) is not None else None,
                }
                if existing is None:
                    session.add(
                        LabelSnapshot(
                            security_code=security_code,
                            trade_date=row.trade_date,
                            label_version=version,
                            **payload,
                        )
                    )
                    inserted += 1
                else:
                    for key, value in payload.items():
                        setattr(existing, key, value)
        session.commit()
    return {"version": version, "inserted": inserted}


def build_feature_snapshots(feature_version: str | None = None) -> dict:
    version = feature_version or settings.default_feature_version
    with SessionLocal() as session:
        rows = list(session.scalars(select(MarketDaily).order_by(MarketDaily.security_code, MarketDaily.trade_date)).all())
        if not rows:
            return {"version": version, "inserted": 0}

        research_profiles = load_research_profiles()
        by_security: dict[str, list[MarketDaily]] = defaultdict(list)
        position_map: dict[str, dict[date, int]] = defaultdict(dict)
        benchmark_rows = list(
            session.scalars(
                select(IndexDaily)
                .where(IndexDaily.index_code == "000001")
                .order_by(IndexDaily.trade_date.asc())
            ).all()
        )
        benchmark_return_5: dict[date, float | None] = {}
        benchmark_return_20: dict[date, float | None] = {}
        benchmark_close_series = [_to_float(row.close) for row in benchmark_rows]
        for index, benchmark_row in enumerate(benchmark_rows):
            close = benchmark_close_series[index]
            benchmark_return_5[benchmark_row.trade_date] = (
                _pct_return(close, benchmark_close_series[index - 5]) if index >= 5 else None
            )
            benchmark_return_20[benchmark_row.trade_date] = (
                _pct_return(close, benchmark_close_series[index - 20]) if index >= 20 else None
            )
        regimes = {
            row.trade_date: row
            for row in session.scalars(select(MarketRegimeDaily).order_by(MarketRegimeDaily.trade_date)).all()
        }
        evidence_rows = list(session.scalars(select(EvidenceItem).where(EvidenceItem.status == "VALID")).all())
        evidence_map: dict[str, list[EvidenceItem]] = defaultdict(list)
        for item in evidence_rows:
            evidence_map[item.security_code].append(item)
        for row in rows:
            series = by_security[row.security_code]
            position_map[row.security_code][row.trade_date] = len(series)
            series.append(row)

        daily_pool_members: dict[date, list[tuple[str, dict]]] = defaultdict(list)
        daily_sector_members: dict[date, dict[str, list[tuple[str, dict]]]] = defaultdict(lambda: defaultdict(list))
        daily_theme_members: dict[date, dict[str, list[tuple[str, dict]]]] = defaultdict(lambda: defaultdict(list))
        daily_macro_members: dict[date, dict[str, list[tuple[str, dict]]]] = defaultdict(lambda: defaultdict(list))
        for security_code, series in by_security.items():
            profile = research_profiles.get(security_code, {})
            sector_name = str(profile.get("sector") or "").strip()
            themes = [str(item).strip() for item in profile.get("themes", []) if str(item).strip()]
            macro_drivers = [str(item).strip() for item in profile.get("macro_drivers", []) if str(item).strip()]
            for index, row in enumerate(series):
                window_20 = series[max(0, index - 20) : index + 1]
                closes = [_to_float(item.close) for item in window_20]
                closes = [item for item in closes if item is not None]
                if len(closes) < 2:
                    continue
                momentum_20 = _pct_return(closes[-1], closes[0])
                benchmark_momentum_20 = benchmark_return_20.get(row.trade_date)
                relative_strength_20 = (
                    momentum_20 - benchmark_momentum_20
                    if momentum_20 is not None and benchmark_momentum_20 is not None
                    else None
                )
                state = {
                    "momentum_20": momentum_20,
                    "relative_strength_20": relative_strength_20,
                }
                daily_pool_members[row.trade_date].append((security_code, state))
                if sector_name:
                    daily_sector_members[row.trade_date][sector_name].append((security_code, state))
                for theme in themes:
                    daily_theme_members[row.trade_date][theme].append((security_code, state))
                for macro_driver in macro_drivers:
                    daily_macro_members[row.trade_date][macro_driver].append((security_code, state))

        inserted = 0
        for security_code, series in by_security.items():
            profile = research_profiles.get(security_code, {})
            sector_name = str(profile.get("sector") or "").strip()
            theme_names = [str(item).strip() for item in profile.get("themes", []) if str(item).strip()]
            macro_driver_names = [str(item).strip() for item in profile.get("macro_drivers", []) if str(item).strip()]
            profile_themes = ([sector_name] if sector_name else []) + theme_names
            supply_chain_keywords = list(profile.get("upstream", [])) + list(profile.get("downstream", []))
            opposing_keywords = list(profile.get("opposing_themes", []))
            macro_keywords = macro_driver_names
            peer_codes = list(profile.get("peer_codes", []))
            for index, row in enumerate(series):
                window_20 = series[max(0, index - 20) : index + 1]
                closes = [_to_float(item.close) for item in window_20]
                closes = [item for item in closes if item is not None]
                volumes = [_to_float(item.volume) for item in window_20]
                volumes = [item for item in volumes if item is not None]
                amounts = [_to_float(item.amount) for item in window_20]
                amounts = [item for item in amounts if item is not None]
                turnover_rates = [_to_float(item.turnover_rate) for item in window_20]
                turnover_rates = [item for item in turnover_rates if item is not None]
                highs = [_to_float(item.high) for item in window_20]
                highs = [item for item in highs if item is not None]
                lows = [_to_float(item.low) for item in window_20]
                lows = [item for item in lows if item is not None]
                if not closes:
                    continue

                momentum_5 = _pct_return(closes[-1], closes[-6]) if len(closes) >= 6 else None
                momentum_10 = _pct_return(closes[-1], closes[-11]) if len(closes) >= 11 else None
                momentum_20 = _pct_return(closes[-1], closes[0]) if len(closes) >= 2 else None
                volatility_5 = _window_volatility(closes[-5:]) if len(closes) >= 5 else None
                daily_returns = [_pct_return(closes[i], closes[i - 1]) for i in range(1, len(closes))]
                daily_returns = [item for item in daily_returns if item is not None]
                return_volatility_5 = _window_volatility(daily_returns[-5:]) if len(daily_returns) >= 5 else None
                avg_volume_5 = _mean(volumes[-5:]) if volumes else None
                avg_volume_20 = _mean(volumes)
                avg_amount_5 = _mean(amounts[-5:]) if amounts else None
                volume_ratio_5_20 = _safe_ratio(avg_volume_5, avg_volume_20)
                amount_ratio_5_20 = _safe_ratio(avg_amount_5, _mean(amounts))
                turnover_avg_5 = _mean(turnover_rates[-5:]) if turnover_rates else None
                close_to_high_20 = _pct_return(closes[-1], max(highs)) if highs else None
                close_to_low_20 = _pct_return(closes[-1], min(lows)) if lows else None
                intraday_range_5 = _mean(
                    [
                        ((_to_float(item.high) or 0.0) - (_to_float(item.low) or 0.0)) / max((_to_float(item.close) or 1.0), 1e-6)
                        for item in window_20[-5:]
                        if _to_float(item.high) is not None and _to_float(item.low) is not None and _to_float(item.close) not in (None, 0)
                    ]
                )
                benchmark_momentum_5 = benchmark_return_5.get(row.trade_date)
                benchmark_momentum_20 = benchmark_return_20.get(row.trade_date)
                relative_strength_5 = (
                    momentum_5 - benchmark_momentum_5
                    if momentum_5 is not None and benchmark_momentum_5 is not None
                    else None
                )
                relative_strength_20 = (
                    momentum_20 - benchmark_momentum_20
                    if momentum_20 is not None and benchmark_momentum_20 is not None
                    else None
                )

                cutoff = row.trade_date - timedelta(days=30)
                security_evidence = [
                    item for item in evidence_map.get(security_code, []) if item.publish_time and item.publish_time.date() <= row.trade_date and item.publish_time.date() >= cutoff
                ]
                positive = sum(1 for item in security_evidence if item.polarity == "POS")
                negative = sum(1 for item in security_evidence if item.polarity == "NEG")
                latest_evidence_date = max((item.publish_time.date() for item in security_evidence if item.publish_time), default=None)
                evidence_recency_days = (
                    (row.trade_date - latest_evidence_date).days
                    if latest_evidence_date is not None
                    else None
                )
                weighted_sentiment_30d = sum(
                    (
                        (1.0 if item.polarity == "POS" else -1.0 if item.polarity == "NEG" else 0.0)
                        * _rolling_weight(row.trade_date, item.publish_time.date())
                    )
                    for item in security_evidence
                    if item.publish_time
                )

                sector_theme_hits: set[str] = set()
                supply_chain_hits: set[str] = set()
                opposing_hits: set[str] = set()
                macro_hits: set[str] = set()
                weighted_theme_score = 0.0
                weighted_supply_score = 0.0
                weighted_opposing_score = 0.0
                weighted_macro_score = 0.0

                for item in security_evidence:
                    if not item.publish_time:
                        continue
                    text = _evidence_text(item)
                    weight = _rolling_weight(row.trade_date, item.publish_time.date())

                    theme_match = _keyword_hits(text, profile_themes)
                    supply_match = _keyword_hits(text, supply_chain_keywords)
                    opposing_match = _keyword_hits(text, opposing_keywords)
                    macro_match = _keyword_hits(text, macro_keywords)

                    sector_theme_hits.update(theme_match)
                    supply_chain_hits.update(supply_match)
                    opposing_hits.update(opposing_match)
                    macro_hits.update(macro_match)

                    weighted_theme_score += len(theme_match) * weight
                    weighted_supply_score += len(supply_match) * weight
                    weighted_opposing_score += len(opposing_match) * weight
                    weighted_macro_score += len(macro_match) * weight

                peer_momentum_20_values: list[float] = []
                peer_relative_strength_20_values: list[float] = []
                peer_positive_count = 0
                peer_available_count = 0
                for peer_code in peer_codes:
                    peer_positions = position_map.get(peer_code)
                    if not peer_positions or row.trade_date not in peer_positions:
                        continue
                    peer_available_count += 1
                    peer_index = peer_positions[row.trade_date]
                    peer_series = by_security.get(peer_code, [])
                    peer_window_20 = peer_series[max(0, peer_index - 20) : peer_index + 1]
                    peer_closes = [_to_float(item.close) for item in peer_window_20]
                    peer_closes = [item for item in peer_closes if item is not None]
                    if len(peer_closes) < 2:
                        continue
                    peer_momentum_20 = _pct_return(peer_closes[-1], peer_closes[0])
                    if peer_momentum_20 is not None:
                        peer_momentum_20_values.append(peer_momentum_20)
                        if peer_momentum_20 > 0:
                            peer_positive_count += 1
                        benchmark_peer_20 = benchmark_return_20.get(row.trade_date)
                        if benchmark_peer_20 is not None:
                            peer_relative_strength_20_values.append(peer_momentum_20 - benchmark_peer_20)

                peer_momentum_20_avg = _mean(peer_momentum_20_values)
                peer_relative_strength_20_avg = _mean(peer_relative_strength_20_values)
                peer_positive_ratio_20 = _safe_ratio(peer_positive_count, peer_available_count) or 0.0
                pool_summary = _summarize_group_entries(daily_pool_members.get(row.trade_date, []), security_code)
                sector_summary = _summarize_group_entries(
                    daily_sector_members.get(row.trade_date, {}).get(sector_name, []),
                    security_code,
                )
                theme_summary = _combine_group_summaries(
                    [
                        _summarize_group_entries(daily_theme_members.get(row.trade_date, {}).get(theme, []), security_code)
                        for theme in theme_names
                    ]
                )
                macro_summary = _combine_group_summaries(
                    [
                        _summarize_group_entries(
                            daily_macro_members.get(row.trade_date, {}).get(macro_driver, []),
                            security_code,
                        )
                        for macro_driver in macro_driver_names
                    ]
                )
                research_layer_coverage_30d = sum(
                    1
                    for count in (
                        len(sector_theme_hits),
                        len(supply_chain_hits),
                        len(opposing_hits),
                        len(macro_hits),
                    )
                    if count > 0
                )
                cross_layer_support_score_30d = (
                    weighted_theme_score
                    + weighted_supply_score
                    + weighted_macro_score
                    - weighted_opposing_score * 1.15
                )
                regime = regimes.get(row.trade_date)

                payload = {
                    "price_volume_json": {
                        "close": closes[-1],
                        "momentum_5": momentum_5,
                        "momentum_10": momentum_10,
                        "momentum_20": momentum_20,
                        "volatility_5": volatility_5,
                        "return_volatility_5": return_volatility_5,
                        "avg_volume_5": avg_volume_5,
                        "avg_volume_20": avg_volume_20,
                        "avg_amount_5": avg_amount_5,
                        "volume_ratio_5_20": volume_ratio_5_20,
                        "amount_ratio_5_20": amount_ratio_5_20,
                        "turnover_avg_5": turnover_avg_5,
                        "intraday_range_5": intraday_range_5,
                        "close_to_high_20": close_to_high_20,
                        "close_to_low_20": close_to_low_20,
                        "benchmark_momentum_5": benchmark_momentum_5,
                        "benchmark_momentum_20": benchmark_momentum_20,
                        "relative_strength_5": relative_strength_5,
                        "relative_strength_20": relative_strength_20,
                    },
                    "event_json": {
                        "evidence_count_30d": len(security_evidence),
                        "positive_count_30d": positive,
                        "negative_count_30d": negative,
                        "net_sentiment_30d": positive - negative,
                        "positive_ratio_30d": (positive / len(security_evidence)) if security_evidence else 0.0,
                        "weighted_sentiment_30d": weighted_sentiment_30d,
                        "evidence_recency_days": evidence_recency_days,
                        "research_profile_present": bool(profile),
                        "peer_count": len(peer_codes),
                        "peer_available_count": peer_available_count,
                        "peer_momentum_20_avg": peer_momentum_20_avg,
                        "peer_relative_strength_20_avg": peer_relative_strength_20_avg,
                        "peer_positive_ratio_20": peer_positive_ratio_20,
                        "sector_theme_hit_count_30d": len(sector_theme_hits),
                        "supply_chain_hit_count_30d": len(supply_chain_hits),
                        "opposing_hit_count_30d": len(opposing_hits),
                        "macro_hit_count_30d": len(macro_hits),
                        "weighted_sector_theme_score_30d": weighted_theme_score,
                        "weighted_supply_chain_score_30d": weighted_supply_score,
                        "weighted_opposing_score_30d": weighted_opposing_score,
                        "weighted_macro_score_30d": weighted_macro_score,
                        "research_layer_coverage_30d": research_layer_coverage_30d,
                        "cross_layer_support_score_30d": cross_layer_support_score_30d,
                        "pool_member_count": pool_summary["member_count"],
                        "pool_momentum_20_avg": pool_summary["momentum_20_avg"],
                        "pool_relative_strength_20_avg": pool_summary["relative_strength_20_avg"],
                        "pool_positive_ratio_20": pool_summary["positive_ratio_20"],
                        "pool_dispersion_20": pool_summary["dispersion_20"],
                        "pool_heat_score_20": pool_summary["heat_score_20"],
                        "sector_member_count": sector_summary["member_count"],
                        "sector_momentum_20_avg": sector_summary["momentum_20_avg"],
                        "sector_relative_strength_20_avg": sector_summary["relative_strength_20_avg"],
                        "sector_positive_ratio_20": sector_summary["positive_ratio_20"],
                        "sector_dispersion_20": sector_summary["dispersion_20"],
                        "sector_heat_score_20": sector_summary["heat_score_20"],
                        "theme_group_count": theme_summary["group_count"],
                        "theme_member_count_avg": theme_summary["member_count_avg"],
                        "theme_momentum_20_avg": theme_summary["momentum_20_avg"],
                        "theme_relative_strength_20_avg": theme_summary["relative_strength_20_avg"],
                        "theme_positive_ratio_20_avg": theme_summary["positive_ratio_20_avg"],
                        "theme_dispersion_20_avg": theme_summary["dispersion_20_avg"],
                        "theme_heat_score_20_avg": theme_summary["heat_score_20_avg"],
                        "macro_group_count": macro_summary["group_count"],
                        "macro_member_count_avg": macro_summary["member_count_avg"],
                        "macro_momentum_20_avg": macro_summary["momentum_20_avg"],
                        "macro_relative_strength_20_avg": macro_summary["relative_strength_20_avg"],
                        "macro_positive_ratio_20_avg": macro_summary["positive_ratio_20_avg"],
                        "macro_dispersion_20_avg": macro_summary["dispersion_20_avg"],
                        "macro_heat_score_20_avg": macro_summary["heat_score_20_avg"],
                    },
                    "market_regime_json": {
                        "regime_type": regime.regime_type if regime else None,
                        "risk_score": regime.risk_score if regime else None,
                        "liquidity_score": regime.liquidity_score if regime else None,
                        "breadth_score": regime.breadth_score if regime else None,
                        "style_score": regime.style_score if regime else None,
                    },
                }
                existing = session.scalar(
                    select(FeatureSnapshot).where(
                        FeatureSnapshot.security_code == security_code,
                        FeatureSnapshot.trade_date == row.trade_date,
                        FeatureSnapshot.feature_version == version,
                    )
                )
                if existing is None:
                    session.add(
                        FeatureSnapshot(
                            security_code=security_code,
                            trade_date=row.trade_date,
                            feature_version=version,
                            **payload,
                        )
                    )
                    inserted += 1
                else:
                    for key, value in payload.items():
                        setattr(existing, key, value)
        session.commit()
    return {"version": version, "inserted": inserted}

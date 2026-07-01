from __future__ import annotations

from apps.api.app.services.fundamental_service import build_numeric_fundamental_snapshot
from apps.api.app.services.valuation_service import build_numeric_valuation_snapshot
from apps.api.app.schemas.features import FeatureSnapshotOut


SECTOR_PRESETS = {
    "创新药": {
        "business_model": "核心看研发管线推进、临床里程碑和商业化放量，不是单纯看短期价格波动。",
        "profit_driver": "利润弹性主要取决于创新药放量、出海进展与医保谈判后的价格体系。",
        "financial_risk": "研发投入高、临床不及预期和医保控费会压缩估值与利润兑现节奏。",
        "valuation_anchor": "更适合按创新药管线质量、商业化能力和中长期收入增速做成长型定价。",
        "quality_tag": "成长研发型",
    },
    "光通信": {
        "business_model": "核心看算力资本开支、光模块升级节奏和海外云厂商订单兑现。",
        "profit_driver": "高速率产品占比、客户结构升级和新技术迭代会决定利润弹性。",
        "financial_risk": "价格竞争、技术路线切换和海外资本开支波动是主要约束。",
        "valuation_anchor": "更适合按景气周期、订单能见度和产品升级逻辑做成长型定价。",
        "quality_tag": "高景气成长型",
    },
    "光模块": {
        "business_model": "核心看算力投资、海外云厂商需求和光模块代际升级。",
        "profit_driver": "高端产品渗透率、订单兑现和良率改善决定利润弹性。",
        "financial_risk": "资本开支波动、价格竞争与技术替代会影响估值扩张。",
        "valuation_anchor": "适合按景气周期、订单斜率和产品结构升级做成长定价。",
        "quality_tag": "高景气成长型",
    },
    "半导体封测": {
        "business_model": "核心看半导体周期、先进封装渗透和下游芯片需求恢复。",
        "profit_driver": "稼动率、先进封装占比和国产替代推进是利润核心。",
        "financial_risk": "库存周期、资本开支强度和行业价格竞争会压制利润释放。",
        "valuation_anchor": "更适合按半导体周期位置、产能利用率和先进封装能力定价。",
        "quality_tag": "周期成长型",
    },
    "晶圆代工": {
        "business_model": "核心看产能利用率、制程升级和国产替代的政策与订单支撑。",
        "profit_driver": "产线稼动率、ASP 和高端制程占比决定利润韧性。",
        "financial_risk": "资本开支大、出口限制和周期下行会抬升经营压力。",
        "valuation_anchor": "适合按产能利用率、制程爬坡和国产替代空间定价。",
        "quality_tag": "重资产成长型",
    },
    "PCB": {
        "business_model": "核心看AI服务器、交换机升级和高端板产品结构提升。",
        "profit_driver": "高端板占比、客户结构和原材料价差决定利润弹性。",
        "financial_risk": "覆铜板等原料涨价与下游通信资本开支波动是主要压力。",
        "valuation_anchor": "适合按AI硬件景气与产品结构升级做周期成长定价。",
        "quality_tag": "制造成长型",
    },
    "覆铜板": {
        "business_model": "核心看电子材料景气、AI硬件需求和下游PCB开工率。",
        "profit_driver": "铜箔/树脂价差、高端材料占比和下游景气是利润核心。",
        "financial_risk": "原料涨价与下游需求回落会压缩盈利空间。",
        "valuation_anchor": "适合按景气周期、价差变化和高端材料渗透定价。",
        "quality_tag": "周期制造型",
    },
    "电子元器件": {
        "business_model": "核心看国产替代、下游电子需求和产品升级节奏。",
        "profit_driver": "产能利用率、产品结构和客户扩张是利润关键。",
        "financial_risk": "下游需求波动、库存周期和价格竞争会压缩利润。",
        "valuation_anchor": "适合按景气度、国产替代进度和订单能见度定价。",
        "quality_tag": "制造周期型",
    },
    "电子材料": {
        "business_model": "核心看下游半导体/PCB/消费电子景气和材料国产替代。",
        "profit_driver": "材料单价、下游开工率和高端产品渗透率决定利润弹性。",
        "financial_risk": "需求回落、库存去化不畅和原料涨价会影响盈利。",
        "valuation_anchor": "适合按材料景气与国产替代进展做成长定价。",
        "quality_tag": "制造成长型",
    },
    "小金属新材料": {
        "business_model": "核心看小金属价格、新材料需求与新能源链景气共振。",
        "profit_driver": "原料价格、产品价差和下游新能源材料需求决定利润弹性。",
        "financial_risk": "周期波动大，原料涨价与下游需求回落会快速压缩利润。",
        "valuation_anchor": "适合按周期位置、价差改善和下游景气强度定价。",
        "quality_tag": "周期弹性型",
    },
    "再生资源与小金属": {
        "business_model": "核心看金属价格、回收政策与再生材料需求释放。",
        "profit_driver": "金属价格、回收量和再生材料景气共同决定利润。",
        "financial_risk": "商品价格回落和政策落地不及预期会削弱盈利弹性。",
        "valuation_anchor": "适合按商品周期与政策催化强度定价。",
        "quality_tag": "周期政策型",
    },
    "新能源设备": {
        "business_model": "核心看光伏/储能装机、海外需求和设备份额提升。",
        "profit_driver": "装机增速、产品结构与海外订单兑现决定利润弹性。",
        "financial_risk": "价格战、贸易摩擦和装机放缓会压制盈利释放。",
        "valuation_anchor": "适合按装机周期、海外订单和产品竞争力定价。",
        "quality_tag": "景气制造型",
    },
    "光伏材料": {
        "business_model": "核心看硅片产业链景气、高纯材料供需与装机增速。",
        "profit_driver": "高纯材料供需、价格走势和下游硅片开工率决定利润。",
        "financial_risk": "光伏价格战、贸易摩擦和装机放缓会造成估值压缩。",
        "valuation_anchor": "适合按景气周期、供需关系和行业份额定价。",
        "quality_tag": "周期制造型",
    },
    "电力": {
        "business_model": "核心看装机结构、电价机制、燃料或来水成本与用电需求。",
        "profit_driver": "电量、电价、燃料成本和来水情况决定利润波动。",
        "financial_risk": "政策定价、燃料成本和季节性供需波动会影响盈利。",
        "valuation_anchor": "更适合按稳定现金流、分红能力和区域供需格局定价。",
        "quality_tag": "公用事业型",
    },
    "汽车零部件": {
        "business_model": "核心看主机厂订单、车型放量和产品渗透率提升。",
        "profit_driver": "客户结构、单车价值量和新业务放量决定利润弹性。",
        "financial_risk": "主机厂压价、价格战和需求走弱会压制利润兑现。",
        "valuation_anchor": "适合按订单成长、渗透率和客户结构升级定价。",
        "quality_tag": "制造成长型",
    },
    "消费电子与车载光学": {
        "business_model": "核心看消费电子复苏、新品周期和车载/AI终端渗透。",
        "profit_driver": "新品出货、客户结构和高端模组占比决定利润弹性。",
        "financial_risk": "消费电子需求疲弱和新品不及预期会削弱估值支撑。",
        "valuation_anchor": "适合按终端复苏、新品周期和车载渗透率定价。",
        "quality_tag": "消费成长型",
    },
    "光学材料": {
        "business_model": "核心看激光、光学器件和高端制造设备需求。",
        "profit_driver": "高端产品放量、资本开支和下游订单决定利润弹性。",
        "financial_risk": "设备投资放缓和海外需求走弱会影响估值修复。",
        "valuation_anchor": "适合按制造资本开支周期和高端产品渗透率定价。",
        "quality_tag": "制造成长型",
    },
    "新材料": {
        "business_model": "核心看高端制造与新能源装备需求扩张。",
        "profit_driver": "材料价差、装备需求和高端替代进度决定利润弹性。",
        "financial_risk": "原料涨价和下游需求走弱会造成周期波动。",
        "valuation_anchor": "适合按材料景气与高端制造需求强度定价。",
        "quality_tag": "周期成长型",
    },
}


def _pick_preset(sector: str | None) -> dict:
    if not sector:
        return {}
    if sector in SECTOR_PRESETS:
        return SECTOR_PRESETS[sector]
    for key, preset in SECTOR_PRESETS.items():
        if key in sector or sector in key:
            return preset
    return {}


def build_lightweight_fundamental_view(profile: dict, security_code: str | None = None) -> dict:
    sector = profile.get("sector")
    preset = _pick_preset(sector)
    themes = profile.get("themes", [])
    upstream = profile.get("upstream", [])
    downstream = profile.get("downstream", [])
    peers = profile.get("peers", [])
    numeric_view = build_numeric_fundamental_snapshot(security_code) if security_code else {
        "status": "UNAVAILABLE",
        "report_date": None,
        "source_name": None,
        "cache_status": "MISS",
        "metrics": {},
        "tags": {
            "revenue_growth_tag": "UNKNOWN",
            "profit_growth_tag": "UNKNOWN",
            "gross_margin_tag": "UNKNOWN",
            "roe_tag": "UNKNOWN",
            "debt_pressure_tag": "UNKNOWN",
            "cashflow_tag": "UNKNOWN",
        },
        "summary": "当前未传入证券代码，无法尝试获取轻量财务指标。",
    }

    if not preset:
        return {
            "quality_tag": "待补充",
            "business_model": "当前经营画像仍较粗，后续需要补更细的主营、盈利与估值摘要。",
            "profit_driver": "当前主要依赖赛道、上下游与量价证据，尚未补入更细财务摘要。",
            "financial_risk": "需要继续补经营质量、负债结构和现金流约束标签。",
            "valuation_anchor": "需要补更细的估值锚点信息。",
            "numeric_status": numeric_view["status"],
            "numeric_report_date": numeric_view["report_date"],
            "numeric_source_name": numeric_view["source_name"],
            "numeric_cache_status": numeric_view["cache_status"],
            "numeric_metrics": numeric_view["metrics"],
            "numeric_tags": numeric_view["tags"],
            "numeric_summary": numeric_view["summary"],
            "peer_count": len(peers),
            "theme_count": len(themes),
            "supply_chain_exposure": {
                "upstream_count": len(upstream),
                "downstream_count": len(downstream),
            },
        }

    return {
        "quality_tag": preset["quality_tag"],
        "business_model": preset["business_model"],
        "profit_driver": preset["profit_driver"],
        "financial_risk": preset["financial_risk"],
        "valuation_anchor": preset["valuation_anchor"],
        "numeric_status": numeric_view["status"],
        "numeric_report_date": numeric_view["report_date"],
        "numeric_source_name": numeric_view["source_name"],
        "numeric_cache_status": numeric_view["cache_status"],
        "numeric_metrics": numeric_view["metrics"],
        "numeric_tags": numeric_view["tags"],
        "numeric_summary": numeric_view["summary"],
        "peer_count": len(peers),
        "theme_count": len(themes),
        "supply_chain_exposure": {
            "upstream_count": len(upstream),
            "downstream_count": len(downstream),
        },
    }


def _capex_intensity_tag(sector: str | None, quality_tag: str | None) -> str:
    sector_text = str(sector or "")
    quality_text = str(quality_tag or "")
    heavy_keywords = ["半导体", "晶圆", "代工", "封测", "电力", "材料", "制造", "设备", "光伏"]
    if any(keyword in sector_text for keyword in heavy_keywords) or "重资产" in quality_text:
        return "HIGH"
    if "成长" in quality_text or "周期" in quality_text:
        return "MID"
    return "LOW"


def build_financial_profile_pack(fundamental_view: dict, profile: dict) -> dict:
    metrics = fundamental_view.get("numeric_metrics") or {}
    tags = fundamental_view.get("numeric_tags") or {}
    sector = profile.get("sector")
    quality_tag = fundamental_view.get("quality_tag")
    revenue_yoy = metrics.get("revenue_yoy")
    net_profit_yoy = metrics.get("net_profit_yoy")
    gross_margin = metrics.get("gross_margin")
    roe = metrics.get("roe")
    debt_to_asset = metrics.get("debt_to_asset")
    operating_cashflow_per_share = metrics.get("operating_cashflow_per_share")
    profitability_tag = str(tags.get("roe_tag") or "UNKNOWN").upper()
    margin_tag = str(tags.get("gross_margin_tag") or "UNKNOWN").upper()
    profit_growth_tag = str(tags.get("profit_growth_tag") or "UNKNOWN").upper()
    debt_tag = str(tags.get("debt_pressure_tag") or "UNKNOWN").upper()
    cashflow_tag = str(tags.get("cashflow_tag") or "UNKNOWN").upper()
    revenue_growth_tag = str(tags.get("revenue_growth_tag") or "UNKNOWN").upper()
    capex_tag = _capex_intensity_tag(sector, quality_tag)

    strengths: list[str] = []
    weaknesses: list[str] = []
    next_checks: list[str] = []

    if profitability_tag in {"MID", "HIGH"} or margin_tag in {"MID", "HIGH"}:
        strengths.append("盈利能力已形成基础支撑")
    if cashflow_tag == "POSITIVE":
        strengths.append("经营现金流为正")
    if debt_tag == "LOW":
        strengths.append("资产负债率压力可控")

    if profitability_tag == "LOW":
        weaknesses.append("ROE 偏低，盈利回报仍弱")
    if margin_tag == "LOW":
        weaknesses.append("毛利率偏低，利润缓冲较薄")
    if cashflow_tag == "NEGATIVE":
        weaknesses.append("经营现金流转负或偏弱")
    if debt_tag == "HIGH":
        weaknesses.append("资产负债率偏高，财务韧性承压")
    if profit_growth_tag == "WEAK":
        weaknesses.append("利润增长偏弱")

    if net_profit_yoy is None:
        next_checks.append("补齐净利润同比，验证盈利弹性是否真实兑现")
    if revenue_yoy is not None and revenue_yoy < 0:
        next_checks.append("继续跟踪营收是否止跌回升")
    if operating_cashflow_per_share is None:
        next_checks.append("补齐经营现金流指标，验证利润质量")
    if capex_tag == "HIGH":
        next_checks.append("继续跟踪资本开支、折旧与产能利用率链条")
    if debt_to_asset is not None and debt_to_asset >= 45:
        next_checks.append("继续跟踪资产负债率与偿债压力变化")

    dimensions = {
        "profitability": {
            "tag": profitability_tag,
            "summary": (
                f"当前毛利率约 {gross_margin:.2f}% 、ROE 约 {roe:.2f}% ，盈利能力判断为 {profitability_tag}。"
                if gross_margin is not None and roe is not None
                else "当前盈利能力指标部分可见，但仍需补齐更多利润率和回报率口径。"
            ),
            "metrics": {
                "gross_margin": gross_margin,
                "roe": roe,
            },
        },
        "earnings_quality": {
            "tag": "GOOD" if cashflow_tag == "POSITIVE" and profit_growth_tag != "WEAK" else ("WEAK" if cashflow_tag == "NEGATIVE" else "MID"),
            "summary": (
                f"净利润同比约 {net_profit_yoy:.2f}% ，每股经营现金流约 {operating_cashflow_per_share:.2f}，当前盈利质量更偏 {'可接受' if cashflow_tag == 'POSITIVE' else '待验证'}。"
                if net_profit_yoy is not None and operating_cashflow_per_share is not None
                else "当前盈利质量只能做轻量判断，仍需利润与现金流同步验证。"
            ),
            "metrics": {
                "net_profit_yoy": net_profit_yoy,
                "operating_cashflow_per_share": operating_cashflow_per_share,
            },
        },
        "operating_efficiency": {
            "tag": "MID" if revenue_growth_tag in {"STRONG", "STABLE"} else ("WEAK" if revenue_growth_tag == "WEAK" else "UNKNOWN"),
            "summary": (
                f"营收同比约 {revenue_yoy:.2f}% ，当前经营效率先以收入扩张与兑现斜率做代理观察。"
                if revenue_yoy is not None
                else "当前缺少周转与运营效率细项，先用营收斜率做轻量替代。"
            ),
            "metrics": {
                "revenue_yoy": revenue_yoy,
            },
        },
        "capital_expenditure": {
            "tag": capex_tag,
            "summary": (
                "当前行业更偏重资产或制造扩张，后续应重点验证 CapEx、折旧和产能利用率是否匹配。"
                if capex_tag == "HIGH"
                else "当前资本开支压力中等，后续仍需补更细 CapEx 与折旧口径。"
                if capex_tag == "MID"
                else "当前资本开支画像偏轻，后续主要关注增长兑现与现金流匹配。"
            ),
            "metrics": {},
        },
        "cashflow": {
            "tag": cashflow_tag,
            "summary": (
                f"每股经营现金流约 {operating_cashflow_per_share:.2f}，现金流状态为 {cashflow_tag}。"
                if operating_cashflow_per_share is not None
                else "当前现金流口径部分缺失，仍需补充经营现金流与利润匹配情况。"
            ),
            "metrics": {
                "operating_cashflow_per_share": operating_cashflow_per_share,
                "debt_to_asset": debt_to_asset,
            },
        },
    }

    status = "AVAILABLE" if str(fundamental_view.get("numeric_status") or "").upper() == "AVAILABLE" else "PARTIAL"
    return {
        "status": status,
        "report_period": fundamental_view.get("numeric_report_date"),
        "data_source": fundamental_view.get("numeric_source_name"),
        "quality_tag": quality_tag,
        "sector": sector,
        "dimensions": dimensions,
        "key_strengths": strengths[:4],
        "key_weaknesses": weaknesses[:5],
        "next_checks": next_checks[:5],
        "summary": "已形成五维轻量财务画像，可用于主结论中的财务约束与脆弱点说明。",
    }


def build_valuation_pack(fundamental_view: dict, profile: dict, security_code: str | None = None) -> dict:
    sector = profile.get("sector")
    peers = profile.get("peers") or []
    quality_tag = fundamental_view.get("quality_tag")
    roe = (fundamental_view.get("numeric_metrics") or {}).get("roe")
    debt_to_asset = (fundamental_view.get("numeric_metrics") or {}).get("debt_to_asset")
    revenue_yoy = (fundamental_view.get("numeric_metrics") or {}).get("revenue_yoy")
    valuation_view = build_numeric_valuation_snapshot(security_code, allow_fetch=True) if security_code else {
        "status": "UNAVAILABLE",
        "as_of_date": None,
        "source_name": None,
        "cache_status": "MISS",
        "current_multiples": {"close": None, "pe_ttm": None, "pb_mrq": None, "ps_ttm": None},
        "historical_percentile": {"lookback_days": 365 * 3, "pe_percentile": None, "pb_percentile": None, "ps_percentile": None},
        "historical_range": {},
        "summary": "当前未传入证券代码，无法获取估值倍数。",
    }

    sector_text = str(sector or "")
    if any(keyword in sector_text for keyword in ["半导体", "晶圆", "封测", "电力", "银行"]):
        method_tag = "PB_ROE_ANCHOR"
    elif any(keyword in sector_text for keyword in ["创新药", "消费电子", "光模块", "汽车零部件", "新能源"]):
        method_tag = "PE_GROWTH_ANCHOR"
    else:
        method_tag = "PE_PB_MIX_ANCHOR"

    if roe is not None and roe >= 10 and (debt_to_asset is None or debt_to_asset < 50):
        margin_of_safety_tag = "POTENTIALLY_DEFENSIVE"
    elif roe is not None and roe < 5:
        margin_of_safety_tag = "WEAK"
    else:
        margin_of_safety_tag = "UNKNOWN"

    readiness = "ANCHOR_ONLY"
    if str(valuation_view.get("status") or "").upper() == "AVAILABLE":
        readiness = "AVAILABLE"
    elif str(fundamental_view.get("numeric_status") or "").upper() == "AVAILABLE":
        readiness = "PARTIAL"

    summary = (
        "当前已具备行业估值锚点、可比公司清单和基础财务约束，但还缺少实时 PE/PB/PS 与历史分位，暂不能可靠地下结论为偏贵或偏便宜。"
    )
    if method_tag == "PB_ROE_ANCHOR":
        summary = "当前更适合用 PB-ROE、产能利用率和重资产兑现链做估值锚定，但实时倍数与历史分位仍待补齐。"
    elif method_tag == "PE_GROWTH_ANCHOR":
        summary = "当前更适合用 PE/增长兑现强度做估值锚定，但实时倍数与历史分位仍待补齐。"
    if readiness == "AVAILABLE":
        summary = f"{valuation_view.get('summary')}。当前估值锚点仍应结合行业方法标签 {method_tag} 一起解读。"

    next_steps = [
        "补充实时 PE/PB/PS 数据",
        "补充至少 3 年历史分位",
        "补充可比公司估值对比口径",
    ]
    if revenue_yoy is not None:
        next_steps.append("结合营收与利润兑现斜率，补安全边际判断")

    peer_snapshots = []
    for peer in peers[:5]:
        peer_code = str(peer.get("security_code") or "")
        peer_name = str(peer.get("security_name") or peer_code)
        peer_valuation = build_numeric_valuation_snapshot(peer_code, allow_fetch=False) if peer_code else None
        peer_current = (peer_valuation or {}).get("current_multiples") or {}
        peer_snapshots.append(
            {
                "security_code": peer_code,
                "security_name": peer_name,
                "pe_ttm": peer_current.get("pe_ttm"),
                "pb_mrq": peer_current.get("pb_mrq"),
                "ps_ttm": peer_current.get("ps_ttm"),
                "status": (peer_valuation or {}).get("status", "UNAVAILABLE"),
            }
        )

    current_multiples = valuation_view.get("current_multiples") or {}
    historical_percentile = valuation_view.get("historical_percentile") or {}
    historical_range = valuation_view.get("historical_range") or {}

    if readiness == "AVAILABLE":
        pe_percentile = historical_percentile.get("pe_percentile")
        pb_percentile = historical_percentile.get("pb_percentile")
        ps_percentile = historical_percentile.get("ps_percentile")
        if any(value is not None and value >= 75 for value in [pe_percentile, pb_percentile, ps_percentile]):
            valuation_tag = "RICH"
        elif any(value is not None and value <= 25 for value in [pe_percentile, pb_percentile, ps_percentile]):
            valuation_tag = "CHEAP"
        else:
            valuation_tag = "NEUTRAL"
    else:
        valuation_tag = "PENDING_MARKET_MULTIPLES"

    return {
        "status": readiness,
        "report_period": valuation_view.get("as_of_date") or fundamental_view.get("numeric_report_date"),
        "data_source": valuation_view.get("source_name") or fundamental_view.get("numeric_source_name"),
        "sector": sector,
        "quality_tag": quality_tag,
        "valuation_method_tag": method_tag,
        "valuation_anchor": fundamental_view.get("valuation_anchor"),
        "current_multiples": current_multiples,
        "historical_percentile": historical_percentile,
        "historical_range": historical_range,
        "comparable_companies": peer_snapshots,
        "reasonable_valuation_range": {
            "status": "AVAILABLE" if readiness == "AVAILABLE" else "PENDING_DATA",
            "lower_bound": historical_range.get("pe_p25") if method_tag != "PB_ROE_ANCHOR" else historical_range.get("pb_p25"),
            "upper_bound": historical_range.get("pe_p75") if method_tag != "PB_ROE_ANCHOR" else historical_range.get("pb_p75"),
            "summary": (
                "当前合理区间先用近3年历史分布做轻量替代，仍不能替代完整目标价模型。"
                if readiness == "AVAILABLE"
                else "当前还没有足够数据给出可靠的合理估值区间。"
            ),
        },
        "margin_of_safety": {
            "tag": margin_of_safety_tag,
            "summary": (
                "当前已具备基础倍数与历史分位，可做轻量安全边际判断，但仍不能替代完整估值模型。"
                if margin_of_safety_tag != "WEAK" and readiness == "AVAILABLE"
                else "当前只能做轻量安全边际判断，仍不能替代真实倍数与历史分位。"
                if margin_of_safety_tag != "WEAK"
                else "当前基础回报偏弱，安全边际判断应更保守。"
            ),
        },
        "valuation_verdict": {
            "tag": valuation_tag,
            "summary": summary,
        },
        "next_steps": next_steps[:4],
    }


def build_capital_flow_view(latest_feature: FeatureSnapshotOut | None) -> dict:
    if latest_feature is None:
        return {
            "activity_level": "UNKNOWN",
            "fund_bias": "UNKNOWN",
            "turnover_band": "UNKNOWN",
            "summary": "缺少最新特征，无法给出资金面摘要。",
        }

    price = latest_feature.price_volume_json or {}
    amount_ratio = float(price.get("amount_ratio_5_20") or 0.0)
    volume_ratio = float(price.get("volume_ratio_5_20") or 0.0)
    turnover_avg = float(price.get("turnover_avg_5") or 0.0)
    relative_strength_20 = float(price.get("relative_strength_20") or 0.0)
    momentum_20 = float(price.get("momentum_20") or 0.0)

    if amount_ratio >= 0.35 or volume_ratio >= 0.35:
        activity_level = "HIGH"
    elif amount_ratio >= 0.10 or volume_ratio >= 0.10:
        activity_level = "MID"
    else:
        activity_level = "LOW"

    flow_score = 0
    if amount_ratio >= 0.20:
        flow_score += 2
    elif amount_ratio <= -0.12:
        flow_score -= 2
    if volume_ratio >= 0.20:
        flow_score += 1
    elif volume_ratio <= -0.12:
        flow_score -= 1
    if relative_strength_20 >= 0.03:
        flow_score += 1
    elif relative_strength_20 <= -0.03:
        flow_score -= 1
    if momentum_20 >= 0.08:
        flow_score += 1
    elif momentum_20 <= -0.06:
        flow_score -= 1

    if flow_score >= 3:
        fund_bias = "INFLOW"
    elif flow_score <= -2:
        fund_bias = "OUTFLOW"
    else:
        fund_bias = "BALANCED"

    if turnover_avg >= 8:
        turnover_band = "HIGH"
    elif turnover_avg >= 3:
        turnover_band = "MID"
    else:
        turnover_band = "LOW"

    summary = (
        f"近5日成交额/成交量相对20日均值的变化分别为 {amount_ratio:.2f} / {volume_ratio:.2f}，"
        f"换手活跃度约 {turnover_avg:.2f}，当前资金行为判断为 {fund_bias}。"
    )

    return {
        "activity_level": activity_level,
        "fund_bias": fund_bias,
        "turnover_band": turnover_band,
        "amount_ratio_5_20": round(amount_ratio, 4),
        "volume_ratio_5_20": round(volume_ratio, 4),
        "turnover_avg_5": round(turnover_avg, 4),
        "summary": summary,
    }

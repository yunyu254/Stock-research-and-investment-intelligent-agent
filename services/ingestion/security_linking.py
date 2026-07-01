from __future__ import annotations

from apps.api.app.services.security_service import load_pool


MARKET_OVERVIEW_KEYWORDS = [
    "A股",
    "沪指",
    "深成指",
    "创业板",
    "科创板",
    "指数",
    "关税",
    "美联储",
    "降息",
    "加息",
]

THEME_KEYWORD_SECURITIES = {
    "芯片": ["688981", "600584", "688041"],
    "半导体": ["688981", "600584", "688041"],
    "存储芯片": ["688981", "600584"],
    "纯硅": ["688981", "600584"],
    "算力": ["601138", "300442", "002335", "603881", "001339"],
    "算力硬件": ["601138", "300442", "002335", "603881", "001339"],
    "人工智能": ["601138", "300442", "001339", "600536", "000066"],
    "机器人": ["688017", "001339", "601138"],
    "光通信": ["300502", "300394", "601869", "002281", "688313"],
    "光模块": ["300502", "300394", "601869", "002281", "688313"],
    "小金属": ["600367", "002645", "600259", "600111", "000831"],
    "稀土": ["600259", "600111", "000831", "002645"],
    "有色": ["600367", "600259", "600111", "000831", "002645"],
    "光伏": ["300274", "001269", "600089", "002335"],
    "新能源": ["300274", "001269", "600089", "002335", "001896", "600505"],
    "医药": ["600276"],
    "创新药": ["600276"],
    "新材料": ["002361", "600367"],
}


def pool_code_map() -> dict[str, dict]:
    return {
        item["security_code"]: item
        for item in load_pool()
        if item["market_type"] in {"A_SHARE", "INDEX"}
    }


def extract_pool_relevance(pool_map: dict[str, dict], text: str) -> tuple[list[str], list[str], bool]:
    direct_codes: list[str] = []
    seen_direct: set[str] = set()
    for code, item in pool_map.items():
        name = item["security_name"]
        if code in text or (name and name in text):
            if code not in seen_direct:
                direct_codes.append(code)
                seen_direct.add(code)

    theme_codes: list[str] = []
    seen_theme: set[str] = set(seen_direct)
    for keyword, codes in THEME_KEYWORD_SECURITIES.items():
        if keyword not in text:
            continue
        for code in codes:
            if code in pool_map and code not in seen_theme:
                theme_codes.append(code)
                seen_theme.add(code)

    is_market_overview = any(keyword in text for keyword in MARKET_OVERVIEW_KEYWORDS)
    return direct_codes, theme_codes, is_market_overview

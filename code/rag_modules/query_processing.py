from dataclasses import dataclass
from typing import List


COMPANY_HINTS = [
    "中电港",
    "宁德时代",
    "中信建投",
    "同花顺",
    "国新健康",
    "上海合晶",
]

FINANCIAL_TERMS = {
    "毛利率": ["主营业务毛利率", "综合毛利率", "分产品毛利率", "毛利率变动", "变动原因", "主要系"],
    "营业收入": ["主营业务收入", "收入", "同比增长", "营业收入构成"],
    "净利润": ["归母净利润", "扣非净利润", "净利润", "同比增长"],
    "宏观形势": ["GDP", "消费", "投资", "出口", "宏观政策", "政策展望", "经济增长"],
    "GDP": ["国内生产总值", "经济增长", "同比增速", "增长目标"],
}


@dataclass
class QueryExpansionResult:
    original_query: str
    expanded_queries: List[str]
    company_hints: List[str]
    term_hints: List[str]


def expand_financial_query(query: str, enabled: bool = True) -> QueryExpansionResult:
    company_hints = [company for company in COMPANY_HINTS if company in query]
    term_hints = _term_hints(query)
    expanded_queries = [query]

    if enabled:
        base_terms = company_hints + term_hints
        if "近三年" in query or "三年" in query:
            base_terms.extend(["报告期", "2020", "2021", "2022"])
        if "变化原因" in query or "变动原因" in query or "原因" in query:
            base_terms.extend(["变动原因", "主要系", "影响因素"])

        if base_terms:
            expanded_queries.append(" ".join(_dedupe(base_terms)))
        for term, aliases in FINANCIAL_TERMS.items():
            if term in query:
                expanded_queries.append(" ".join(_dedupe(company_hints + aliases)))

    return QueryExpansionResult(
        original_query=query,
        expanded_queries=_dedupe(expanded_queries),
        company_hints=company_hints,
        term_hints=term_hints,
    )


def _term_hints(query: str) -> List[str]:
    hints = []
    for term, aliases in FINANCIAL_TERMS.items():
        if term in query:
            hints.append(term)
            hints.extend(aliases)
    return _dedupe(hints)


def _dedupe(items: List[str]) -> List[str]:
    seen = set()
    result = []
    for item in items:
        if not item or item in seen:
            continue
        seen.add(item)
        result.append(item)
    return result

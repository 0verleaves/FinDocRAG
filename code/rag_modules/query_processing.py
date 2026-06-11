from dataclasses import dataclass
from typing import List


COMPANY_HINTS = [
    "中电港",
    "宁德时代",
    "中信建投",
    "招商局集团",
    "同花顺",
    "国新健康",
    "上海合晶",
    "容百新能源",
    "比亚迪",
    "政府工作报告",
    "中国货币政策执行报告",
    "货币政策执行报告",
    "民营经济",
    "福建",
    "共享储能",
    "海上风电",
    "锂电池",
    "AI芯片",
    "数字技术",
]

FINANCIAL_TERMS = {
    "毛利率": ["主营业务毛利率", "综合毛利率", "分产品毛利率", "毛利率变动", "变动原因", "主要系"],
    "营业收入": ["主营业务收入", "收入", "同比增长", "营业收入构成"],
    "净利润": ["归母净利润", "扣非净利润", "净利润", "同比增长"],
    "归属于": ["归属于上市公司股东的净利润", "归属于母公司股东的净利润", "归母净利润", "同比增长"],
    "主要业务": ["报告期内公司从事的主要业务", "主要业务", "主要产品", "产品及其用途"],
    "销量": ["销售量", "销量", "生产量", "库存量", "动力电池系统", "锂离子电池", "GWh"],
    "研发费用": ["研发费用", "研发投入", "同比增长", "技术持续升级", "产品不断出新"],
    "研发投入": ["研发费用", "研发投入", "同比增长", "技术持续升级", "产品不断出新"],
    "分季度": ["分季度主要财务指标", "第一季度", "第二季度", "第三季度", "第四季度"],
    "四个季度": ["分季度主要财务指标", "第一季度", "第二季度", "第三季度", "第四季度"],
    "资产负债率": ["发行人基本财务情况", "净资产", "资产负债率", "年均可分配利润"],
    "可分配利润": ["发行人基本财务情况", "净资产", "资产负债率", "年均可分配利润"],
    "募集资金": ["募集资金使用计划", "募集资金净额", "偿还", "用途", "本期债券"],
    "假设": ["相关财务数据的模拟调整", "募集资金净额", "用途为", "偿还", "本期债券"],
    "发行前": ["发行上市前", "发行人基本财务情况", "最近一期期末净资产", "资产负债率", "年均可分配利润"],
    "动力电池系统": ["动力电池系统", "储能电池系统", "电池材料及回收", "分产品", "营业收入", "毛利率"],
    "储能电池系统": ["动力电池系统", "储能电池系统", "电池材料及回收", "分产品", "营业收入", "毛利率"],
    "电池材料": ["动力电池系统", "储能电池系统", "电池材料及回收", "分产品", "营业收入", "毛利率"],
    "上半年": ["内容摘要", "上半年国内生产总值", "CPI", "货币信贷合理增长", "稳健的货币政策精准有力"],
    "经济增速": ["经济增速", "二季度", "环比增长", "青年失业率", "失业压力"],
    "青年失业": ["青年失业率", "失业压力", "二季度", "经济增速"],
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

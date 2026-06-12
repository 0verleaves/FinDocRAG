import re
from dataclasses import asdict, dataclass
from typing import Dict, List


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
    "主要预期目标": ["今年发展主要预期目标", "国内生产总值增长", "城镇新增就业", "居民消费价格"],
    "预期目标": ["今年发展主要预期目标", "国内生产总值增长", "城镇新增就业", "居民消费价格"],
    "稳健货币政策": ["稳健的货币政策", "贷款", "融资成本", "普惠小微贷款"],
    "贷款支持": ["贷款", "贷款增加", "普惠小微贷款", "制造业贷款"],
}

DOC_TYPE_HINTS = {
    "年报": ["annual_report", "年度报告", "主要会计数据", "报告期内公司从事的主要业务"],
    "年度报告": ["annual_report", "年报", "主要会计数据", "报告期内公司从事的主要业务"],
    "募集说明书": ["bond_prospectus", "募集资金使用计划", "发行人基本财务情况", "本期债券"],
    "债券": ["bond_prospectus", "募集资金使用计划", "发行人基本财务情况", "本期债券"],
    "政府工作报告": ["policy_document", "政策目标", "过去五年", "今年发展主要预期目标"],
    "货币政策执行报告": ["policy_document", "内容摘要", "货币政策", "货币信贷概况"],
    "招股说明书": ["prospectus", "主营业务", "经营成果", "毛利率"],
    "研报": ["research_report", "投资要点", "盈利预测", "行业观点"],
}

SECTION_HINTS = {
    "主要业务": ["报告期内公司从事的主要业务", "主要业务", "主要产品及其用途"],
    "营业收入": ["主要会计数据", "营业收入构成", "营业收入和营业成本"],
    "净利润": ["主要会计数据", "主要财务指标", "利润表"],
    "归属于": ["主要会计数据", "主要财务指标"],
    "毛利率": ["主营业务分行业", "分产品", "营业收入或营业利润10%以上"],
    "销量": ["公司实物销售收入是否大于劳务收入", "概述"],
    "研发费用": ["费用", "技术持续升级", "研发投入"],
    "研发投入": ["费用", "技术持续升级", "研发投入"],
    "分季度": ["分季度主要财务指标"],
    "四个季度": ["分季度主要财务指标"],
    "资产负债率": ["发行人基本财务情况", "主要财务数据和财务指标"],
    "可分配利润": ["发行人基本财务情况"],
    "募集资金": ["募集资金使用计划", "募集资金规模", "发行后公司资产负债结构的变化"],
    "假设": ["发行后公司资产负债结构的变化", "相关财务数据的模拟调整"],
    "上半年": ["内容摘要"],
}

METRIC_ALIASES = {
    "营业收入": ["营业收入", "主营业务收入", "收入"],
    "净利润": ["净利润", "归母净利润", "归属于母公司股东的净利润", "归属于上市公司股东的净利润"],
    "毛利率": ["毛利率", "综合毛利率", "主营业务毛利率"],
    "销量": ["销量", "销售量", "生产量", "库存量", "GWh"],
    "研发费用": ["研发费用", "研发投入"],
    "资产负债率": ["资产负债率", "净资产", "年均可分配利润"],
    "募集资金": ["募集资金", "募集资金净额", "募集资金使用计划", "用途"],
    "GDP": ["GDP", "国内生产总值", "经济增长"],
}

MAX_REWRITE_QUERIES = 5


@dataclass
class FinancialQueryPlan:
    original_query: str
    normalized_query: str
    expanded_queries: List[str]
    entities: List[str]
    metrics: List[str]
    metric_hints: List[str]
    section_hints: List[str]
    doc_type_hints: List[str]
    years: List[str]

    def to_dict(self) -> Dict[str, List[str] | str]:
        return asdict(self)


@dataclass
class QueryExpansionResult:
    original_query: str
    expanded_queries: List[str]
    company_hints: List[str]
    term_hints: List[str]
    metric_hints: List[str]
    section_hints: List[str]
    doc_type_hints: List[str]
    years: List[str]
    query_plan: FinancialQueryPlan


def expand_financial_query(query: str, enabled: bool = True) -> QueryExpansionResult:
    plan = build_financial_query_plan(query, enabled=enabled)

    return QueryExpansionResult(
        original_query=query,
        expanded_queries=plan.expanded_queries,
        company_hints=plan.entities,
        term_hints=_dedupe(plan.metric_hints + plan.section_hints + plan.doc_type_hints),
        metric_hints=plan.metric_hints,
        section_hints=plan.section_hints,
        doc_type_hints=plan.doc_type_hints,
        years=plan.years,
        query_plan=plan,
    )


def build_financial_query_plan(query: str, enabled: bool = True) -> FinancialQueryPlan:
    entities = extract_entities(query)
    metrics = extract_metrics(query)
    years = extract_years(query)
    section_hints = extract_section_hints(query, metrics)
    doc_type_hints = extract_doc_type_hints(query)
    metric_hints = extract_metric_hints(query, metrics)
    normalized_query = normalize_financial_query(
        query,
        entities,
        metrics,
        years,
        metric_hints,
        section_hints,
        doc_type_hints,
    )
    expanded_queries = build_rewrite_queries(
        original_query=query,
        normalized_query=normalized_query,
        entities=entities,
        metrics=metrics,
        metric_hints=metric_hints,
        section_hints=section_hints,
        doc_type_hints=doc_type_hints,
        years=years,
        enabled=enabled,
    )
    return FinancialQueryPlan(
        original_query=query,
        normalized_query=normalized_query,
        expanded_queries=expanded_queries,
        entities=entities,
        metrics=metrics,
        metric_hints=metric_hints,
        section_hints=section_hints,
        doc_type_hints=doc_type_hints,
        years=years,
    )


def extract_entities(query: str) -> List[str]:
    return [company for company in COMPANY_HINTS if company in query]


def extract_metrics(query: str) -> List[str]:
    metrics = []
    for metric, aliases in METRIC_ALIASES.items():
        if metric in query or any(alias in query for alias in aliases):
            metrics.append(metric)
    return _dedupe(metrics)


def extract_years(query: str) -> List[str]:
    years = re.findall(r"(?:19|20)\d{2}", query)
    if "近三年" in query or "三年" in query:
        years.extend(["报告期", "2020", "2021", "2022"])
    if "上半年" in query:
        years.append("上半年")
    if "一季度" in query or "第一季度" in query:
        years.append("第一季度")
    if "二季度" in query or "第二季度" in query:
        years.append("第二季度")
    if "四个季度" in query:
        years.extend(["第一季度", "第二季度", "第三季度", "第四季度"])
    return _dedupe(years)


def extract_doc_type_hints(query: str) -> List[str]:
    hints = []
    for keyword, aliases in DOC_TYPE_HINTS.items():
        if keyword in query:
            hints.extend(aliases)
    return _dedupe(hints)


def extract_section_hints(query: str, metrics: List[str]) -> List[str]:
    hints = []
    for keyword, aliases in SECTION_HINTS.items():
        if keyword in query or keyword in metrics:
            hints.extend(aliases)
    if "变化原因" in query or "变动原因" in query or "原因" in query:
        hints.extend(["变动原因", "主要系", "影响因素"])
    return _dedupe(hints)


def extract_metric_hints(query: str, metrics: List[str]) -> List[str]:
    hints = _term_hints(query)
    for metric in metrics:
        hints.extend(METRIC_ALIASES.get(metric, []))
    return _dedupe(hints)


def normalize_financial_query(
    query: str,
    entities: List[str],
    metrics: List[str],
    years: List[str],
    metric_hints: List[str],
    section_hints: List[str],
    doc_type_hints: List[str],
) -> str:
    readable_doc_hints = [hint for hint in doc_type_hints if "_" not in hint]
    terms = _dedupe(
        entities
        + years
        + metrics
        + metric_hints[:6]
        + section_hints[:4]
        + readable_doc_hints[:4]
    )
    if not terms:
        return query
    return " ".join(terms)


def build_rewrite_queries(
    *,
    original_query: str,
    normalized_query: str,
    entities: List[str],
    metrics: List[str],
    metric_hints: List[str],
    section_hints: List[str],
    doc_type_hints: List[str],
    years: List[str],
    enabled: bool,
) -> List[str]:
    if not enabled:
        return [original_query]

    queries = [original_query]
    legacy_query = build_legacy_query(original_query, entities)
    if legacy_query:
        queries.append(legacy_query)
    queries.append(normalized_query)
    if entities and metric_hints:
        queries.append(" ".join(_dedupe(entities + years + metric_hints[:8])))
    if entities and section_hints:
        queries.append(" ".join(_dedupe(entities + section_hints[:8])))
    if entities and doc_type_hints and (section_hints or metric_hints):
        queries.append(" ".join(_dedupe(entities + doc_type_hints[:5] + section_hints[:5] + metric_hints[:5])))
    if years and (metrics or metric_hints):
        queries.append(" ".join(_dedupe(entities + years + metrics + metric_hints[:5])))
    return _dedupe(queries)[:MAX_REWRITE_QUERIES]


def build_legacy_query(query: str, entities: List[str]) -> str:
    terms = entities + _term_hints(query)
    if "近三年" in query or "三年" in query:
        terms.extend(["报告期", "2020", "2021", "2022"])
    if "变化原因" in query or "变动原因" in query or "原因" in query:
        terms.extend(["变动原因", "主要系", "影响因素"])
    if "多少" in query or "哪些" in query:
        terms.extend(["主要", "情况"])
    return " ".join(_dedupe(terms))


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

from pathlib import Path
from typing import Tuple


FILENAME_RULES = [
    ("news_digest", 0.95, ["早报", "财经早餐"]),
    ("annual_report", 0.95, ["年报", "年度报告"]),
    ("prospectus", 0.95, ["招股说明书"]),
    ("bond_prospectus", 0.95, ["募集说明"]),
    ("sponsor_report", 0.95, ["保荐书"]),
    ("announcement", 0.9, ["公告", "业绩预告", "业绩快报", "限制性股票"]),
    ("policy_report", 0.9, ["货币政策执行报告", "货币政策", "政策展望"]),
    ("policy_document", 0.9, ["政府工作报告", "国务院", "意见"]),
    ("opinion_article", 0.85, ["任泽平", "徐高", "延长交易时间"]),
]

CONTENT_RULES = [
    ("annual_report", 0.85, ["年度报告", "重要提示", "财务报表"]),
    ("prospectus", 0.85, ["招股说明书", "首次公开发行", "发行人声明"]),
    ("bond_prospectus", 0.85, ["募集说明书", "债券", "受托管理人"]),
    ("sponsor_report", 0.85, ["保荐书", "保荐机构", "保荐代表人"]),
    ("research_report", 0.8, ["证券研究报告", "投资评级", "风险提示", "分析师"]),
    ("policy_report", 0.8, ["货币政策执行报告", "中国人民银行"]),
    ("policy_document", 0.8, ["国务院", "通知", "意见"]),
    ("news_digest", 0.75, ["早报", "财经早餐", "财联社", "格隆汇"]),
]

RESEARCH_FILENAME_HINTS = [
    "研究",
    "量化选股",
    "产业链",
    "AI",
    "芯片",
    "储能",
    "风电",
    "电车",
    "金融机构",
    "投资机遇",
]


def classify_document(file_path: Path, preview_text: str = "") -> Tuple[str, float]:
    name = file_path.name
    for doc_type, confidence, keywords in FILENAME_RULES:
        if any(keyword in name for keyword in keywords):
            return doc_type, confidence

    if any(keyword in name for keyword in RESEARCH_FILENAME_HINTS):
        return "research_report", 0.75

    for doc_type, confidence, keywords in CONTENT_RULES:
        if any(keyword in preview_text for keyword in keywords):
            return doc_type, confidence

    return "unknown", 0.4

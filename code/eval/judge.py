import json
import logging
import re
from typing import Any, Dict, List

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from rag_modules.generation_integration import KimiChat, load_moonshot_api_key


logger = logging.getLogger(__name__)


JUDGE_PROMPT = """你是金融 RAG 系统的评估员。请只根据给定问题、检索上下文和模型回答打分。

评分维度：
1. faithfulness：回答中的事实、数字、结论是否能被上下文支持。0 表示大量幻觉，1 表示完全忠实。
2. answer_relevance：回答是否直接、完整地回答用户问题。0 表示答非所问，1 表示完全相关。

请返回严格 JSON，不要输出 Markdown：
{{
  "faithfulness": 0.0,
  "answer_relevance": 0.0,
  "reason": "一句中文说明"
}}
"""


class LLMJudge:
    def __init__(self, model_name: str = "kimi-k2.5", max_tokens: int = 512):
        api_key = load_moonshot_api_key()
        if not api_key:
            raise ValueError("请设置 MOONSHOT_API_KEY 环境变量，或在 code/api_key.txt 中填写。")
        self.llm = KimiChat(
            model=model_name,
            max_tokens=max_tokens,
            moonshot_api_key=api_key,
        )
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", JUDGE_PROMPT),
            (
                "human",
                "问题:\n{question}\n\n检索上下文:\n{context}\n\n模型回答:\n{answer}",
            ),
        ])

    def evaluate(self, question: str, docs: List[Document], answer: str) -> Dict[str, Any]:
        context = _compact_context(docs)
        chain = self.prompt | self.llm | StrOutputParser()
        raw = chain.invoke({"question": question, "context": context, "answer": answer})
        parsed = _parse_json(raw)
        return {
            "faithfulness": _clamp_score(parsed.get("faithfulness")),
            "answer_relevance": _clamp_score(parsed.get("answer_relevance")),
            "reason": parsed.get("reason", ""),
            "raw": raw,
        }


class SkippedJudge:
    def evaluate(self, question: str, docs: List[Document], answer: str) -> Dict[str, Any]:
        return {
            "faithfulness": "skipped",
            "answer_relevance": "skipped",
            "reason": "judge disabled",
        }


def create_judge(enabled: bool, model_name: str = "kimi-k2.5"):
    if not enabled:
        return SkippedJudge()
    return LLMJudge(model_name=model_name)


def _compact_context(docs: List[Document], max_chars: int = 6000) -> str:
    parts = []
    total = 0
    for index, doc in enumerate(docs, 1):
        metadata = doc.metadata
        header = (
            f"[{index}] {metadata.get('file_name')} "
            f"p.{metadata.get('page_start')}-{metadata.get('page_end') or metadata.get('page_start')} "
            f"chunk_id={metadata.get('chunk_id')}"
        )
        content = " ".join(doc.page_content.split())
        block = f"{header}\n{content}\n"
        remaining = max_chars - total
        if remaining <= 0:
            break
        if len(block) > remaining:
            block = block[:remaining]
        parts.append(block)
        total += len(block)
    return "\n---\n".join(parts)


def _parse_json(raw: str) -> Dict[str, Any]:
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if not match:
            raise
        return json.loads(match.group(0))


def _clamp_score(value: Any) -> float:
    try:
        score = float(value)
    except (TypeError, ValueError):
        return 0.0
    return max(0.0, min(1.0, score))

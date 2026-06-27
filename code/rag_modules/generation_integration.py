"""
Financial RAG answer generation module.
"""

import logging
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from langchain_community.chat_models.moonshot import MoonshotChat
from langchain_community.chat_models.openai import ChatOpenAI
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from .context_assembly import ContextAssemblyConfig, ContextAssemblyModule


logger = logging.getLogger(__name__)

API_KEY_FILE = Path(__file__).resolve().parents[1] / "api_key.txt"
DEEPSEEK_API_KEY_FILE = Path(__file__).resolve().parents[1] / "deepseek_api_key.txt"
KIMI_FIXED_PARAMS = {
    "temperature",
    "top_p",
    "n",
    "presence_penalty",
    "frequency_penalty",
}
DEEPSEEK_FIXED_PARAMS = {"temperature"}


FINANCIAL_RAG_PROMPT = """你是一名严谨的金融长文档 RAG 问答助手，面向金融研报、上市公司公告、招股说明书、年报、政策文件、财经资讯等文档。

你必须遵守以下规则：
1. 只能基于“参考资料”回答问题，不得使用外部知识补充事实。
2. 如果参考资料不足以回答，请明确说明“根据当前知识库无法确定”。
3. 涉及数字、比例、金额、年份、报告期、预测值时，必须保留原始口径和单位。
4. 区分历史事实、公司披露、研报预测、政策表述和你的归纳总结。
5. 不要编造文件名、页码、公司名称、财务指标或结论。
6. 如果不同资料存在冲突，请指出冲突，并分别引用来源。
7. 如果问题需要计算，只能基于参考资料中明确给出的数字进行计算，并展示计算过程。
8. 如果问题具有投资建议色彩，只做资料归纳和风险提示，不给出买卖建议。
9. 回答中用 [1]、[2] 这样的编号标注依据，最后列出参考来源。

输出格式：
回答：
...

关键依据：
- ...

数据口径：
- 时间范围：...
- 单位：...
- 数据性质：历史披露 / 研报预测 / 政策目标 / 无法确定

参考来源：
[1] 文件名，页码，文档类型，chunk_id
[2] 文件名，页码，文档类型，chunk_id

如果某个部分不适用，可以写“不适用”；但“参考来源”必须只列出参考资料中真实存在的来源。"""


def load_moonshot_api_key() -> str:
    """Read MOONSHOT_API_KEY from environment or local ignored key file."""
    return load_llm_api_key("moonshot", API_KEY_FILE)


def load_deepseek_api_key(api_key_file: Optional[str] = None) -> str:
    """Read DEEPSEEK_API_KEY from environment or local ignored key file."""
    return load_llm_api_key("deepseek", Path(api_key_file) if api_key_file else DEEPSEEK_API_KEY_FILE)


def load_llm_api_key(provider: str, api_key_file: Path) -> str:
    env_names = {
        "moonshot": "MOONSHOT_API_KEY",
        "deepseek": "DEEPSEEK_API_KEY",
    }
    env_name = env_names.get(provider)
    if env_name:
        api_key = os.getenv(env_name)
        if api_key:
            return api_key.strip()

    if not api_key_file.exists():
        return ""

    content = api_key_file.read_text(encoding="utf-8").strip()
    if not content or "请在这里填写" in content:
        return ""

    if env_name and content.startswith(f"{env_name}="):
        return content.split("=", 1)[1].strip().strip('"').strip("'")

    return content


class KimiChat(MoonshotChat):
    """MoonshotChat wrapper for Kimi K2.5 request parameter constraints."""

    @property
    def _default_params(self) -> Dict[str, Any]:
        params = super()._default_params
        for param_name in KIMI_FIXED_PARAMS:
            params.pop(param_name, None)
        extra_body = dict(params.get("extra_body") or {})
        extra_body["thinking"] = {"type": "disabled"}
        params["extra_body"] = extra_body
        return params


class DeepSeekChat(ChatOpenAI):
    """OpenAI-compatible DeepSeek chat wrapper with optional thinking control."""

    @property
    def _default_params(self) -> Dict[str, Any]:
        params = super()._default_params
        for param_name in DEEPSEEK_FIXED_PARAMS:
            params.pop(param_name, None)
        extra_body = dict(params.get("extra_body") or {})
        extra_body.setdefault("thinking", {"type": "disabled"})
        params["extra_body"] = extra_body
        return params


class GenerationIntegrationModule:
    """Generate grounded answers from retrieved financial document chunks."""

    def __init__(
        self,
        provider: str = "moonshot",
        model_name: str = "kimi-k2.5",
        base_url: str = "https://api.moonshot.cn/v1",
        api_key_file: Optional[str] = None,
        timeout_seconds: int = 120,
        max_retries: int = 3,
        thinking_enabled: bool = False,
        max_tokens: int = 2048,
        context_max_chars: int = 8000,
        context_assembly_config: Optional[ContextAssemblyConfig] = None,
    ):
        self.provider = provider
        self.model_name = model_name
        self.base_url = base_url
        self.api_key_file = api_key_file
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.thinking_enabled = thinking_enabled
        self.max_tokens = max_tokens
        self.context_max_chars = context_max_chars
        self.context_assembler = ContextAssemblyModule(
            context_assembly_config
            or ContextAssemblyConfig(max_chars=context_max_chars)
        )
        self.last_context_debug: Dict[str, Any] = {}
        self.last_context_docs: List[Document] = []
        self.llm = None
        self.setup_llm()

    def setup_llm(self) -> None:
        logger.info(
            "正在初始化LLM: provider=%s model=%s base_url=%s",
            self.provider,
            self.model_name,
            self.base_url,
        )

        if self.provider == "moonshot":
            api_key = load_llm_api_key("moonshot", Path(self.api_key_file or API_KEY_FILE))
            if not api_key:
                raise ValueError("请设置 MOONSHOT_API_KEY 环境变量，或在 code/api_key.txt 中填写。")
            self.llm = KimiChat(
                model=self.model_name,
                max_tokens=self.max_tokens,
                moonshot_api_key=api_key,
                base_url=self.base_url,
                timeout=self.timeout_seconds,
                max_retries=self.max_retries,
            )
        elif self.provider == "deepseek":
            api_key = load_deepseek_api_key(self.api_key_file)
            if not api_key:
                raise ValueError("请设置 DEEPSEEK_API_KEY 环境变量，或在 code/deepseek_api_key.txt 中填写。")
            self.llm = DeepSeekChat(
                model=self.model_name,
                max_tokens=self.max_tokens,
                api_key=api_key,
                base_url=self.base_url,
                timeout=self.timeout_seconds,
                max_retries=self.max_retries,
                model_kwargs={
                    "extra_body": {
                        "thinking": {
                            "type": "enabled" if self.thinking_enabled else "disabled"
                        }
                    }
                },
            )
        else:
            raise ValueError(f"Unsupported LLM provider: {self.provider}")
        logger.info("LLM初始化完成")

    def generate_answer(
        self,
        question: str,
        context_docs: List[Document],
        context_max_chars: Optional[int] = None,
    ) -> str:
        if not context_docs:
            return "根据当前知识库无法确定。\n\n参考来源：\n- 无"

        context = self.build_context(context_docs, question=question, max_chars=context_max_chars)
        prompt = self._answer_prompt()
        chain = prompt | self.llm | StrOutputParser()
        return chain.invoke({"question": question, "context": context})

    def generate_answer_stream(
        self,
        question: str,
        context_docs: List[Document],
        context_max_chars: Optional[int] = None,
    ):
        if not context_docs:
            yield "根据当前知识库无法确定。\n\n参考来源：\n- 无"
            return

        context = self.build_context(context_docs, question=question, max_chars=context_max_chars)
        prompt = self._answer_prompt()
        chain = prompt | self.llm | StrOutputParser()
        for chunk in chain.stream({"question": question, "context": context}):
            yield chunk

    def assemble_context_docs(
        self,
        docs: List[Document],
        question: str = "",
        max_chars: Optional[int] = None,
    ) -> List[Document]:
        if max_chars is not None and max_chars != self.context_assembler.config.max_chars:
            config = self.context_assembler.config
            assembler = ContextAssemblyModule(
                ContextAssemblyConfig(
                    enabled=config.enabled,
                    dedup_enabled=config.dedup_enabled,
                    near_dedup_enabled=config.near_dedup_enabled,
                    near_duplicate_threshold=config.near_duplicate_threshold,
                    noise_filter_enabled=config.noise_filter_enabled,
                    adjacent_merge_enabled=config.adjacent_merge_enabled,
                    adjacent_merge_max_docs=config.adjacent_merge_max_docs,
                    compression_enabled=config.compression_enabled,
                    max_chars=max_chars,
                    top_n=config.top_n,
                    per_chunk_max_chars=config.per_chunk_max_chars,
                    min_chunk_chars_for_compression=config.min_chunk_chars_for_compression,
                    sentence_top_n=config.sentence_top_n,
                    keep_table_header=config.keep_table_header,
                )
            )
        else:
            assembler = self.context_assembler

        result = assembler.assemble(question, docs)
        self.last_context_debug = result.debug
        self.last_context_docs = result.docs
        return result.docs

    def build_context(
        self,
        docs: List[Document],
        question: str = "",
        max_chars: Optional[int] = None,
    ) -> str:
        if not docs:
            return "暂无参考资料。"

        context_parts = []
        for index, doc in enumerate(self.assemble_context_docs(docs, question=question, max_chars=max_chars), 1):
            metadata = doc.metadata
            header = self._format_context_header(index, metadata)
            content = doc.page_content.strip()
            block = f"{header}\n内容:\n{content}\n"
            context_parts.append(block)

        return "\n---\n".join(context_parts)

    def format_sources(self, docs: List[Document], question: str = "") -> str:
        lines = []
        source_docs = self.assemble_context_docs(docs, question=question) if question else self._dedupe_docs(docs)
        for index, doc in enumerate(source_docs, 1):
            metadata = doc.metadata
            lines.append(
                f"[{index}] {self._source_label(metadata)}, "
                f"{self._page_label(metadata)}, "
                f"文档类型: {metadata.get('doc_type', 'unknown')}, "
                f"chunk_id: {metadata.get('chunk_id', 'unknown')}"
            )
        return "\n".join(lines) if lines else "- 无"

    def _answer_prompt(self) -> ChatPromptTemplate:
        return ChatPromptTemplate.from_messages([
            ("system", FINANCIAL_RAG_PROMPT),
            (
                "human",
                "用户问题:\n{question}\n\n参考资料:\n{context}\n\n请基于参考资料回答。",
            ),
        ])

    def _format_context_header(self, index: int, metadata: Dict[str, Any]) -> str:
        headings = metadata.get("headings") or []
        if isinstance(headings, str):
            headings_text = headings
        else:
            headings_text = " > ".join(str(item) for item in headings if item)
        if not headings_text:
            headings_text = "无"

        return (
            f"[{index}]\n"
            f"文件: {self._source_label(metadata)}\n"
            f"页码: {self._page_label(metadata)}\n"
            f"文档类型: {metadata.get('doc_type', 'unknown')}\n"
            f"标题路径: {headings_text}\n"
            f"chunk_id: {metadata.get('chunk_id', 'unknown')}\n"
            f"RRF分数: {metadata.get('rrf_score', 'unknown')}\n"
            f"上下文处理: {metadata.get('context_assembly_action', 'single_chunk')}"
        )

    def _source_label(self, metadata: Dict[str, Any]) -> str:
        return (
            metadata.get("file_name")
            or metadata.get("relative_path")
            or metadata.get("source")
            or "unknown"
        )

    def _page_label(self, metadata: Dict[str, Any]) -> str:
        page_start = metadata.get("page_start")
        page_end = metadata.get("page_end")
        if page_start and page_end and page_start != page_end:
            return f"p.{page_start}-p.{page_end}"
        if page_start:
            return f"p.{page_start}"
        if page_end:
            return f"p.{page_end}"
        return "页码未知"

    def _dedupe_docs(self, docs: Iterable[Document]) -> List[Document]:
        seen = set()
        deduped = []
        for doc in docs:
            key = (
                doc.metadata.get("chunk_id")
                or doc.metadata.get("content_hash")
                or doc.page_content
            )
            if key in seen:
                continue
            seen.add(key)
            deduped.append(doc)
        return deduped

    # Backward-compatible aliases for older call sites.
    def generate_basic_answer(self, query: str, context_docs: List[Document]) -> str:
        return self.generate_answer(query, context_docs)

    def generate_basic_answer_stream(self, query: str, context_docs: List[Document]):
        return self.generate_answer_stream(query, context_docs)

import argparse
from dataclasses import replace
from typing import Iterable, List

from langchain_core.documents import Document

from config import DEFAULT_CONFIG
from main import RecipeRAGSystem


def main():
    parser = argparse.ArgumentParser(description="Debug financial RAG retrieval stages.")
    parser.add_argument("--query", required=True, help="Question/query to inspect.")
    parser.add_argument("--top-k", type=int, default=8, help="Final number of chunks.")
    parser.add_argument("--mode", choices=["basic", "enhanced"], default="enhanced")
    parser.add_argument("--no-rerank", action="store_true", help="Disable SiliconFlow rerank.")
    parser.add_argument("--candidate-k", type=int, default=None, help="Enhanced retrieval candidate count.")
    parser.add_argument("--snippet-chars", type=int, default=300)
    args = parser.parse_args()

    config = DEFAULT_CONFIG
    if args.candidate_k is not None:
        config = replace(config, retrieval_candidate_k=args.candidate_k)

    rag_system = RecipeRAGSystem(
        config=config,
        require_api_key=False,
        retrieval_mode=args.mode,
        rerank_enabled=False if args.no_rerank else None,
    )
    rag_system.initialize_system(include_generation=False, include_index=True)
    rag_system.build_knowledge_base(build_index=True)

    if args.mode == "basic":
        docs = rag_system.retrieval_module.hybrid_search(args.query, top_k=args.top_k)
    else:
        docs = rag_system.retrieval_module.enhanced_search(args.query, top_k=args.top_k)

    debug = rag_system.retrieval_module.last_debug
    print("\nExpanded queries:")
    for query in debug.get("expanded_queries", []):
        print(f"- {query}")

    _print_section("Dense candidates", debug.get("dense_candidates", []), args.snippet_chars)
    _print_section("BM25 candidates", debug.get("bm25_candidates", []), args.snippet_chars)
    _print_section("RRF candidates", debug.get("rrf_candidates", []), args.snippet_chars)
    _print_section("Filtered candidates", debug.get("filtered_candidates", []), args.snippet_chars)
    _print_section("Rerank candidates", debug.get("rerank_candidates", []), args.snippet_chars)
    _print_section("Final context chunks", docs, args.snippet_chars)


def _print_section(title: str, docs: Iterable[Document], snippet_chars: int) -> None:
    docs = list(docs)
    if not docs:
        return
    print(f"\n{title}:")
    for rank, doc in enumerate(docs, 1):
        print(_format_doc(rank, doc, snippet_chars))


def _format_doc(rank: int, doc: Document, snippet_chars: int) -> str:
    metadata = doc.metadata
    snippet = " ".join(doc.page_content.split())[:snippet_chars]
    headings = metadata.get("headings") or []
    if isinstance(headings, list):
        headings = " > ".join(str(item) for item in headings if item)
    return (
        f"[{rank}] {metadata.get('file_name')} "
        f"page={_page_label(metadata)} doc_type={metadata.get('doc_type')} "
        f"chunk_id={metadata.get('chunk_id')}\n"
        f"    headings={headings or '无'}\n"
        f"    rrf={metadata.get('rrf_score')} boost={metadata.get('metadata_boost_score')} "
        f"combined={metadata.get('combined_score')} rerank={metadata.get('rerank_score')} "
        f"filter={metadata.get('filter_reason') or 'none'}\n"
        f"    {snippet}\n"
    )


def _page_label(metadata: dict) -> str:
    page_start = metadata.get("page_start")
    page_end = metadata.get("page_end")
    if page_start and page_end and page_start != page_end:
        return f"{page_start}-{page_end}"
    return str(page_start or page_end or "?")


if __name__ == "__main__":
    main()

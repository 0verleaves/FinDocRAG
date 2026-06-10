import argparse
from pathlib import Path
from typing import List

from main import RecipeRAGSystem


DEFAULT_QUESTIONS = [
    "中信建投政策研究报告预计2023年GDP增速能否实现5%目标？",
    "中电港近三年的主营业务毛利率情况如何？变化原因是什么？",
    "中信建投对2023年宏观形势的主要判断是什么？",
    "宁德时代2022年营业收入是多少？",
    "当前知识库是否说明了OpenAI GPT-5.4-mini的训练数据来源？",
]


def load_questions(path: str) -> List[str]:
    question_path = Path(path)
    return [
        line.strip()
        for line in question_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]


def main():
    parser = argparse.ArgumentParser(description="Run financial RAG QA smoke tests.")
    parser.add_argument("--questions-file", default=None, help="UTF-8 text file with one question per line.")
    parser.add_argument("--max-questions", type=int, default=None, help="Limit the number of questions to run.")
    parser.add_argument("--top-k", type=int, default=5, help="Number of chunks used for each answer.")
    parser.add_argument("--retrieval-mode", choices=["basic", "enhanced"], default=None)
    parser.add_argument("--no-rerank", action="store_true", help="Disable rerank for enhanced retrieval.")
    parser.add_argument("--show-context", action="store_true", help="Print retrieved context before each answer.")
    parser.add_argument("--no-stream", action="store_true", help="Disable streaming answer output.")
    args = parser.parse_args()

    questions = load_questions(args.questions_file) if args.questions_file else DEFAULT_QUESTIONS
    if args.max_questions is not None:
        questions = questions[:args.max_questions]

    rag_system = RecipeRAGSystem(
        require_api_key=True,
        retrieval_mode=args.retrieval_mode,
        rerank_enabled=False if args.no_rerank else None,
    )
    rag_system.initialize_system(include_generation=True, include_index=True)
    rag_system.build_knowledge_base(build_index=True)

    for index, question in enumerate(questions, 1):
        print(f"\n{'=' * 80}")
        print(f"问题 {index}: {question}")
        print("=" * 80)
        response = rag_system.ask_question(
            question,
            stream=not args.no_stream,
            top_k=args.top_k,
            show_context=args.show_context,
        )
        if args.no_stream:
            print(response)
        else:
            for chunk in response:
                print(chunk, end="", flush=True)
            print("")


if __name__ == "__main__":
    main()

import argparse
from pathlib import Path

from config import DEFAULT_CONFIG
from rag_modules import DataPreparationModule
from rag_modules.chunk_quality import ChunkQualityConfig


def main():
    parser = argparse.ArgumentParser(description="Generate a PDF ingestion quality report.")
    parser.add_argument("--data-path", default=DEFAULT_CONFIG.data_path)
    parser.add_argument(
        "--output-dir",
        default=str(Path(__file__).resolve().parent / "ingestion_reports"),
    )
    parser.add_argument("--limit", type=int, default=None, help="Limit the number of PDF files to process.")
    parser.add_argument("--offset", type=int, default=0, help="Skip this many matched PDF files before processing.")
    parser.add_argument("--file", dest="file_filter", default=None, help="Process one matching PDF path or file name.")
    parser.add_argument("--no-index", action="store_true", help="Accepted for CLI consistency; this report never indexes.")
    parser.add_argument(
        "--parser-mode",
        choices=["docling_no_ocr", "docling_ocr"],
        default=DEFAULT_CONFIG.parser_mode,
        help="Docling parser mode.",
    )
    args = parser.parse_args()

    data_module = DataPreparationModule(
        args.data_path,
        limit=args.limit,
        offset=args.offset,
        file_filter=args.file_filter,
        parser_mode=args.parser_mode,
        docling_do_table_structure=DEFAULT_CONFIG.docling_do_table_structure,
        docling_batch_size=DEFAULT_CONFIG.docling_batch_size,
        docling_queue_max_size=DEFAULT_CONFIG.docling_queue_max_size,
        docling_cache_enabled=DEFAULT_CONFIG.docling_cache_enabled,
        docling_cache_path=DEFAULT_CONFIG.docling_cache_path,
        chunk_tokenizer_model=DEFAULT_CONFIG.chunk_tokenizer_model,
        chunk_max_tokens=DEFAULT_CONFIG.chunk_max_tokens,
        chunk_quality_config=ChunkQualityConfig(
            enabled=DEFAULT_CONFIG.chunk_quality_enabled,
            tiny_chars=DEFAULT_CONFIG.chunk_tiny_chars,
            short_chars=DEFAULT_CONFIG.chunk_short_chars,
            long_chars=DEFAULT_CONFIG.chunk_long_chars,
            split_target_chars=DEFAULT_CONFIG.chunk_split_target_chars,
            split_overlap_chars=DEFAULT_CONFIG.chunk_split_overlap_chars,
            tiny_standalone_enabled=DEFAULT_CONFIG.chunk_tiny_standalone_enabled,
            tiny_keep_if_financial=DEFAULT_CONFIG.chunk_tiny_keep_if_financial,
            tiny_attach_to_neighbor=DEFAULT_CONFIG.chunk_tiny_attach_to_neighbor,
        ),
    )
    data_module.load_documents()
    data_module.chunk_documents()
    json_path, md_path = data_module.export_ingestion_report(args.output_dir)
    stats = data_module.get_statistics()

    print(f"PDF files: {stats['total_files']}")
    print(f"Candidate PDF files: {stats['total_candidate_files']}")
    print(f"Build scope: {stats['build_scope']}")
    print(f"Parser mode: {stats['parser_mode']}")
    print(f"Docling cache enabled: {stats['docling_cache_enabled']}")
    print(f"Docling cache hits: {stats['docling_cache_hits']}")
    print(f"Docling cache misses: {stats['docling_cache_misses']}")
    print(f"Docling cache hit rate: {stats['docling_cache_hit_rate']:.1%}")
    print(f"Selected files: {len(stats['selected_files'])}")
    print(f"Pages: {stats['total_pages']}")
    print(f"Characters: {stats['total_characters']}")
    print(f"Chunks: {stats['total_chunks']}")
    print(f"Average chunk size: {stats['avg_chunk_size']:.1f}")
    print(f"Short chunks (<100 chars): {stats['short_chunks']}")
    print(f"Long chunks (>2500 chars): {stats['long_chunks']}")
    print(f"Chunk size buckets: {stats['chunk_size_buckets']}")
    print(f"Chunk quality counts: {stats['chunk_quality_counts']}")
    print(f"Raw chunks before quality pass: {stats['chunk_quality_raw_chunk_count']}")
    print(f"Final chunks after quality pass: {stats['chunk_quality_final_chunk_count']}")
    print(f"Boilerplate chunks dropped: {stats['chunk_quality_boilerplate_dropped']}")
    print(f"Tiny chunks before quality pass: {stats['chunk_quality_tiny_chunks_seen']}")
    print(f"Tiny chunks dropped: {stats['chunk_quality_tiny_chunks_dropped']}")
    print(f"Tiny chunks attached to metadata: {stats['chunk_quality_tiny_chunks_attached_to_metadata']}")
    print(f"Tiny chunks merged into content: {stats['chunk_quality_tiny_chunks_merged_into_content']}")
    print(f"Standalone tiny chunks after quality pass: {stats['chunk_quality_standalone_tiny_chunks']}")
    print(f"Short chunks merged: {stats['chunk_quality_short_chunks_merged']}")
    print(f"Title chunks merged into headings: {stats['chunk_quality_title_chunks_merged']}")
    print(f"Long chunks split: {stats['chunk_quality_long_chunks_split']}")
    print(f"Split child chunks created: {stats['chunk_quality_split_child_chunks']}")
    print(f"Chunks missing required metadata: {stats['chunks_missing_required_metadata']}")
    print(f"Document types: {stats['doc_types']}")
    print(f"Chunks by document type: {stats['chunks_by_doc_type']}")
    print(f"Failed documents: {stats['failed_documents']}")
    print(f"Parser warnings: {stats['warning_count']}")
    print(f"Suspect documents: {stats['suspect_documents']}")
    print(f"JSON report: {json_path}")
    print(f"Markdown report: {md_path}")


if __name__ == "__main__":
    main()

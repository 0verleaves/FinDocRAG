import argparse
from pathlib import Path

from config import DEFAULT_CONFIG
from rag_modules import DataPreparationModule


def main():
    parser = argparse.ArgumentParser(description="Generate a PDF ingestion quality report.")
    parser.add_argument("--data-path", default=DEFAULT_CONFIG.data_path)
    parser.add_argument(
        "--output-dir",
        default=str(Path(__file__).resolve().parent / "ingestion_reports"),
    )
    args = parser.parse_args()

    data_module = DataPreparationModule(args.data_path)
    data_module.load_documents()
    data_module.chunk_documents()
    json_path, md_path = data_module.export_ingestion_report(args.output_dir)
    stats = data_module.get_statistics()

    print(f"PDF files: {stats['total_files']}")
    print(f"Pages: {stats['total_pages']}")
    print(f"Characters: {stats['total_characters']}")
    print(f"Chunks: {stats['total_chunks']}")
    print(f"Failed documents: {stats['failed_documents']}")
    print(f"JSON report: {json_path}")
    print(f"Markdown report: {md_path}")


if __name__ == "__main__":
    main()

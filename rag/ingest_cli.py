from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from dotenv import load_dotenv

from rag.dashscope_ingestion import build_dashscope_ingestion_pipeline


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="使用百炼 text-embedding-v4 向量化文档并写入 OpenSearch"
    )
    parser.add_argument("paths", nargs="+", type=Path, help="PDF、DOCX、MD 或 TXT")
    parser.add_argument("--document-id", help="仅导入单个文件时可指定稳定 ID")
    parser.add_argument(
        "--recreate-index",
        action="store_true",
        help="删除并重建整个索引（会清空已有向量）",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="只解析和分块，不调用百炼、不写入 OpenSearch",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.document_id and len(args.paths) != 1:
        raise SystemExit("--document-id 只能与单个文件一起使用")
    if args.dry_run and args.recreate_index:
        raise SystemExit("--dry-run 与 --recreate-index 不能同时使用")

    load_dotenv(PROJECT_ROOT / ".env", override=False)
    pipeline = build_dashscope_ingestion_pipeline(PROJECT_ROOT)
    if args.recreate_index:
        deleted = pipeline.store.delete_index()
        print("已删除旧索引" if deleted else "索引尚不存在")

    for path in args.paths:
        if args.dry_run:
            document_id, documents = pipeline.prepare_document(path, args.document_id)
            print(
                json.dumps(
                    {
                        "document_id": document_id,
                        "source_file": path.name,
                        "chunks": len(documents),
                        "preview": documents[:2],
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
        else:
            report = pipeline.ingest(path, args.document_id)
            print(json.dumps(asdict(report), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

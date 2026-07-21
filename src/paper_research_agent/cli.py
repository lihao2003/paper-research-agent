"""Command-line interface for deterministic library operations and Agent queries."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from paper_research_agent.application import PaperResearchApplication
from paper_research_agent.config import load_settings
from paper_research_agent.domain.models import EvaluationSample
from paper_research_agent.evaluation import EvaluationRunner
from paper_research_agent.rag.media_debug import (
    MediaExtractionDebugger,
    parse_page_specification,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="paper-agent", description="Evidence-grounded paper research agent")
    parser.add_argument("--config", type=Path, help="YAML configuration path")
    parser.add_argument("--offline", action="store_true", help="Use FakeLLM/FakeEmbedding; no API/network calls")
    subparsers = parser.add_subparsers(dest="command", required=True) #创建子命令解析器

    ingest = subparsers.add_parser("ingest", help="Ingest and index a PDF")
    ingest.add_argument("pdf", type=Path)

    subparsers.add_parser("list", help="List active papers")

    delete = subparsers.add_parser("delete", help="Delete a paper and all derived data")
    delete.add_argument("document_id")

    ask = subparsers.add_parser("ask", help="Run the bounded research workflow")
    ask.add_argument("question")
    ask.add_argument("--document-id", action="append", default=[], dest="document_ids")
    ask.add_argument("--thread-id")

    evaluate = subparsers.add_parser("evaluate", help="Run an offline evaluation dataset")
    evaluate.add_argument("dataset", type=Path)
    evaluate.add_argument("--output", type=Path, default=Path("data/evaluation/results"))

    media = subparsers.add_parser(
        "extract-media", help="Run only Figure/Table detection and crop debugging"
    )
    media.add_argument("pdf", type=Path)
    media.add_argument(
        "--output", type=Path, default=Path("data/media_debug/latest")
    )
    media.add_argument(
        "--pages", help="Optional 1-based pages, for example: 2,5,9-12"
    )

    subparsers.add_parser("health", help="Check storage and provider health")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    offline = args.offline or os.getenv("PAPER_AGENT_OFFLINE", "").lower() in {"1", "true", "yes"}
    if args.command == "extract-media":
        try:
            result = MediaExtractionDebugger().extract(
                args.pdf,
                args.output,
                page_numbers=parse_page_specification(args.pages),
            )
            print(result.model_dump_json(indent=2))
            return 0
        except Exception as exc:
            print(
                json.dumps(
                    {"error": type(exc).__name__, "message": str(exc)},
                    ensure_ascii=False,
                ),
                file=sys.stderr,
            )
            return 1
    application = PaperResearchApplication(load_settings(args.config), offline=offline)
    try:
        if args.command == "ingest":
            print(f"正在解析并索引：{args.pdf}", file=sys.stderr, flush=True)
            result = application.documents.add_document(args.pdf)
            print(result.model_dump_json(indent=2))
        elif args.command == "list":
            print(json.dumps(
                [item.model_dump(mode="json") for item in application.documents.list_documents()],
                ensure_ascii=False, indent=2,
            ))
        elif args.command == "delete":
            removed = application.documents.delete_document(args.document_id)
            print(json.dumps({"document_id": args.document_id, "removed": removed}))
        elif args.command == "ask":
            state = application.workflow.invoke(
                args.question, args.document_ids, thread_id=args.thread_id,
            )
            print(state.model_dump_json(indent=2))
        elif args.command == "evaluate":
            samples = [
                EvaluationSample.model_validate(item)
                for item in json.loads(args.dataset.read_text(encoding="utf-8"))
            ]
            evaluator = EvaluationRunner(application.retriever)
            rows = evaluator.run(samples)
            json_path, csv_path = evaluator.export(rows, args.output)
            print(json.dumps({"samples": len(rows), "json": str(json_path), "csv": str(csv_path)}))
        elif args.command == "health":
            print(json.dumps(application.health(), ensure_ascii=False, indent=2))
        return 0
    except Exception as exc:
        print(json.dumps({"error": type(exc).__name__, "message": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 1
    finally:
        application.close()


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Standalone CLI script to index the corpus, run the 5-config ablation, and export print-ready assets."""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

# Add backend/ to Python path cleanly when invoked from veritrace/ root
REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import get_settings
from app.evaluation.report_exporter import export_report_bundle
from app.evaluation.runner import ORDERED_CONFIG_NAMES, AblationRunner
from app.schemas.evaluation import AblationReport, EvalConfigName, EvalRunRequest
from app.services.document_store import DocumentStore, LocalModelManager
from app.services.llm_client import GeminiClient
from app.services.orchestrator import VeriTraceOrchestrator
from app.services.retriever import HybridRetriever


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run VeriTrace 5-configuration quantitative ablation benchmark & export report bundle."
    )
    parser.add_argument(
        "--questions",
        type=int,
        default=25,
        help="Number of benchmark questions (1..25; default: 25).",
    )
    parser.add_argument(
        "--configs",
        type=str,
        default="all",
        help="Comma-separated configs or 'all' (plain_llm,naive_rag,hybrid_rerank_rag,crag_rag,veritrace_full,veritrace_finetuned).",
    )
    parser.add_argument(
        "--export-dir",
        type=str,
        default="exports/report_bundle",
        help="Directory for CSVs, Markdown/LaTeX tables, and 300-DPI white-bg PNG charts.",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Ignore SQLite disk cache and force fresh LLM evaluation calls.",
    )
    parser.add_argument(
        "--force-reindex",
        action="store_true",
        help="Force re-indexing all 5 academic corpus documents.",
    )
    return parser.parse_args()


def _fmt_pct(val: float | None) -> str:
    return f"{val * 100:5.1f}%" if val is not None else "   -- "


def _print_ascii_summary(report: AblationReport) -> None:
    print("\n" + "=" * 114)
    print(f"VERITRACE ABLATION BENCHMARK SUMMARY  (Run: {report.run_id} | Questions: {report.dataset_size})")
    print("=" * 114)
    header = (
        f"{'Configuration':<18} | {'Acc':>6} | {'Faith':>6} | {'Halluc':>6} | "
        f"{'Abst':>6} | {'Rec@5':>6} | {'MRR':>6} | {'NDCG@5':>6} | {'Lat(s)':>6} | {'Tokens':>7}"
    )
    print(header)
    print("-" * 114)
    for s in report.summaries:
        print(
            f"{s.display_name:<18} | {_fmt_pct(s.answer_accuracy)} | {_fmt_pct(s.faithfulness_score)} | "
            f"{_fmt_pct(s.hallucination_rate)} | {_fmt_pct(s.abstention_accuracy)} | "
            f"{_fmt_pct(s.recall_at_5)} | {_fmt_pct(s.mrr)} | {_fmt_pct(s.ndcg_at_5)} | "
            f"{s.mean_latency_s:6.2f} | {s.mean_tokens_per_query:7.0f}"
        )
    print("=" * 114)


async def _run_cli(args: argparse.Namespace) -> int:
    settings = get_settings()
    if not settings.has_api_key:
        print(
            "ERROR: GEMINI_API_KEY is not configured. Copy .env.example to .env and set GEMINI_API_KEY.",
            file=sys.stderr,
        )
        return 1

    if args.configs.strip().lower() == "all":
        configs: list[EvalConfigName] = list(ORDERED_CONFIG_NAMES)
    else:
        requested = [c.strip() for c in args.configs.split(",") if c.strip()]
        invalid = [c for c in requested if c not in ORDERED_CONFIG_NAMES]
        if invalid:
            print(f"ERROR: Unknown config(s): {invalid}. Valid: {ORDERED_CONFIG_NAMES}", file=sys.stderr)
            return 1
        configs = requested  # type: ignore[assignment]

    print("[1/4] Loading local retrieval & reranking models...")
    models = LocalModelManager(settings)
    models.load_models()
    print(f"      Loaded on device={models.device}: {settings.embedding_model} + {settings.reranker_model}")

    print("[2/4] Ensuring 5-document academic corpus is indexed...")
    store = DocumentStore(settings=settings, model_manager=models)
    corpus_res = store.load_benchmark_corpus(force=args.force_reindex)
    print(f"      {corpus_res.message}")

    retriever = HybridRetriever(store=store)
    llm_client = GeminiClient(settings=settings)
    orchestrator = VeriTraceOrchestrator(retriever=retriever, llm_client=llm_client)
    runner = AblationRunner(
        store=store,
        orchestrator=orchestrator,
        llm_client=llm_client,
        settings=settings,
    )

    print(
        f"[3/4] Running ablation study: {len(configs)} configs x {args.questions} questions "
        f"(cache={'OFF' if args.no_cache else 'ON'})..."
    )
    final_report: AblationReport | None = None
    eval_req = EvalRunRequest(
        configs=configs,
        max_questions=max(1, min(25, args.questions)),
        use_cache=not args.no_cache,
    )

    async for event in runner.stream_ablation(eval_req):
        etype = event.get("type")
        if etype == "question_complete":
            cache_tag = "CACHE" if event.get("from_cache") else "LIVE "
            acc = event.get("answer_accuracy")
            acc_str = f"acc={acc:.2f}" if acc is not None else f"abstain={event.get('abstention_correct')}"
            print(
                f"      [{event['completed']:3d}/{event['total_tasks']:3d}] [{cache_tag}] "
                f"{event['config_name']:<17} {event['question_id']} ({event['category']:<17}) "
                f"| {acc_str:<13} | faith={event['faithfulness_score']:.2f} "
                f"| halluc={event['hallucination_rate']:.2f} | ETA {event['eta_s']}s"
            )
        elif etype == "eval_complete":
            final_report = AblationReport.model_validate(event["report"])
        elif etype == "error":
            print(f"ERROR during ablation run: {event.get('message')}", file=sys.stderr)
            return 1

    if final_report is None:
        print("ERROR: Evaluation did not produce a final report.", file=sys.stderr)
        return 1

    _print_ascii_summary(final_report)

    export_path = Path(args.export_dir)
    if not export_path.is_absolute():
        export_path = (REPO_ROOT / export_path).resolve()

    print(f"[4/4] Exporting print-ready CSV, Markdown, LaTeX, and 300-DPI PNG charts to {export_path} ...")
    assets, zip_path = export_report_bundle(final_report, export_path)
    for asset in assets:
        print(f"      - {asset}")
    print(f"      - ZIP bundle: {zip_path}")
    print("Done.")
    return 0


def main() -> None:
    args = _parse_args()
    raise SystemExit(asyncio.run(_run_cli(args)))


if __name__ == "__main__":
    main()

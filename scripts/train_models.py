#!/usr/bin/env python3
"""Standalone CLI to build zero-leakage datasets, train both PyTorch models, and export charts."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import get_settings
from app.evaluation.report_exporter import (
    plot_05_training_curves_and_confusion,
    plot_06_base_vs_finetuned_retrieval,
)
from app.training.dataset_builder import build_training_datasets
from app.training.train_embedder import train_embedder_model
from app.training.train_nli_auditor import train_nli_auditor_model


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train VeriTrace v2.0 local PyTorch models.")
    parser.add_argument("--rebuild-data", action="store_true", help="Rebuild training datasets from corpus.")
    parser.add_argument("--embedder-epochs", type=int, default=5, help="Epochs for BGE-small fine-tuning.")
    parser.add_argument("--nli-epochs", type=int, default=8, help="Epochs for MiniLM-L6 3-class NLI verifier.")
    parser.add_argument("--only-nli", action="store_true", help="Only retrain Model #2 (Local NLI) and re-export charts.")
    parser.add_argument("--batch-size", type=int, default=4, help="Micro batch size (default 4 + grad_accum=2, 4GB VRAM safe).")
    parser.add_argument("--export-dir", type=str, default="exports/report_bundle", help="Chart output dir.")
    return parser.parse_args()


def _on_progress(event: dict[str, object]) -> None:
    model = event.get("model")
    data = event.get("data", {})
    if not isinstance(data, dict):
        return
    if model == "embedder":
        print(
            f"   [Embedder] Epoch {data.get('epoch')}: "
            f"train_loss={data.get('train_loss'):.4f} | val_loss={data.get('val_loss'):.4f} | "
            f"R@1={data.get('recall_at_1')*100:.1f}% | R@5={data.get('recall_at_5')*100:.1f}% | "
            f"MRR@5={data.get('mrr_at_5')*100:.1f}% | NDCG@5={data.get('ndcg_at_5')*100:.1f}%"
        )
    elif model == "nli":
        print(
            f"   [Local NLI] Epoch {data.get('epoch')}: "
            f"train_loss={data.get('train_loss'):.4f} | val_loss={data.get('val_loss'):.4f} | "
            f"val_acc={data.get('val_accuracy')*100:.1f}% | macro_f1={data.get('val_macro_f1')*100:.1f}%"
        )


def main() -> int:
    args = _parse_args()
    settings = get_settings()
    settings.ensure_directories()

    print("[1/4] Building zero-leakage datasets from curated corpus...")
    manifest = build_training_datasets(settings, force=args.rebuild_data)
    rt_info = manifest["retrieval_triplets"]
    nli_info = manifest["nli_claims"]
    print(
        f"      Retrieval triplets: {rt_info['total']} (train={rt_info['train']}, val={rt_info['val']}, "
        f"max_eval_sim={rt_info['max_eval_similarity']}, rejected_leak={rt_info['rejected_for_leakage']})"
    )
    print(
        f"      NLI claim pairs:    {nli_info['total']} (train={nli_info['train']}, val={nli_info['val']}, "
        f"classes={nli_info['class_counts']}, max_eval_sim={nli_info['max_eval_similarity']}, "
        f"rejected_leak={nli_info['rejected_for_leakage']})"
    )

    if args.only_nli and (settings.models_dir / "embedder_training_report.json").exists():
        import json as _json

        print("\n[2/4] Reusing saved Model #1 (BGE-small) report (--only-nli)...")
        emb_report = _json.loads((settings.models_dir / "embedder_training_report.json").read_text(encoding="utf-8"))
    else:
        print("\n[2/4] Fine-tuning Model #1 — BAAI/bge-small-en-v1.5 (MultipleNegativesRankingLoss)...")
        emb_report = train_embedder_model(
            settings,
            epochs=args.embedder_epochs,
            batch_size=args.batch_size,
            progress_callback=_on_progress,
        )
        print(
            f"      Saved -> {emb_report['saved_path']} | Best Epoch: {emb_report['best_epoch']} | "
            f"Time: {emb_report['training_time_s']}s | Device: {emb_report['device']}"
        )

    print("\n[3/4] Fine-tuning Model #2 — cross-encoder/ms-marco-MiniLM-L-6-v2 (3-class NLI Auditor)...")
    nli_report = train_nli_auditor_model(
        settings,
        epochs=args.nli_epochs,
        batch_size=args.batch_size,
        progress_callback=_on_progress,
    )
    print(
        f"      Saved -> {nli_report['saved_path']} | Best Epoch: {nli_report['best_epoch']} | "
        f"Acc: {nli_report['best_accuracy']*100:.1f}% | Macro-F1: {nli_report['best_macro_f1']*100:.1f}% | "
        f"Time: {nli_report['training_time_s']}s | Device: {nli_report['device']}"
    )

    print("\n[4/4] Exporting 300-DPI white-background training charts...")
    export_dir = Path(args.export_dir)
    if not export_dir.is_absolute():
        export_dir = (REPO_ROOT / export_dir).resolve()
    chart_05 = export_dir / "05_training_curves_and_nli_confusion.png"
    chart_06 = export_dir / "06_base_vs_finetuned_retrieval.png"
    plot_05_training_curves_and_confusion(emb_report, nli_report, chart_05)
    plot_06_base_vs_finetuned_retrieval(emb_report, chart_06)
    print(f"      - {chart_05}")
    print(f"      - {chart_06}")

    print("\n" + "=" * 78)
    print("VERITRACE v2.0 TRAINING SUMMARY")
    print("=" * 78)
    b = emb_report["base_metrics"]
    ft = emb_report["finetuned_metrics"]
    print(
        f"Model #1 (BGE-small) | R@1: {b['recall_at_1']*100:.1f}% -> {ft['recall_at_1']*100:.1f}% | "
        f"R@5: {b['recall_at_5']*100:.1f}% -> {ft['recall_at_5']*100:.1f}% | "
        f"MRR@5: {b['mrr_at_5']*100:.1f}% -> {ft['mrr_at_5']*100:.1f}% | "
        f"NDCG@5: {b['ndcg_at_5']*100:.1f}% -> {ft['ndcg_at_5']*100:.1f}%"
    )
    print(
        f"Model #2 (Local NLI) | Best Val Accuracy: {nli_report['best_accuracy']*100:.1f}% | "
        f"Macro-F1: {nli_report['best_macro_f1']*100:.1f}% | "
        f"Confusion Matrix: {nli_report['confusion_matrix']}"
    )
    print("=" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

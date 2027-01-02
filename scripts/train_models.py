#!/usr/bin/env python3
"""VeriTrace v2.5 full PyTorch training CLI: BGE-base GradCache + DeBERTa-v3-base LoRA + Calibration + OOD."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import get_settings
from app.training.train_embedder import train_embedder_model
from app.training.train_nli_auditor import train_nli_auditor_model


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train VeriTrace v2.5 research-grade PyTorch models.")
    parser.add_argument("--embedder-epochs", type=int, default=3)
    parser.add_argument("--msmarco-limit", type=int, default=4500)
    parser.add_argument("--nli-epochs", type=int, default=3)
    parser.add_argument("--only-embedder", action="store_true")
    parser.add_argument("--only-nli", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    settings = get_settings()
    settings.ensure_directories()

    emb_report = None
    nli_report = None

    if not args.only_nli:
        print("\n" + "=" * 86)
        print("[1/2] TRAINING MODEL #1: BAAI/bge-base-en-v1.5 (GradCache MNRL, bf16)")
        print("=" * 86)
        emb_report = train_embedder_model(
            settings,
            epochs=args.embedder_epochs,
            msmarco_limit=args.msmarco_limit,
        )
        print(
            f"      Saved -> {emb_report['saved_path']} | Best Ep: {emb_report['best_epoch']} | "
            f"Time: {emb_report['training_time_s']}s | Precision: {emb_report['precision']}"
        )
        print(f"      SciFact OOD Base -> FT: {emb_report['scifact_ood_base']} -> {emb_report['scifact_ood_finetuned']}")
        print(f"      VeriTrace Corpus Base -> FT: {emb_report['veritrace_corpus_base']} -> {emb_report['veritrace_corpus_finetuned']}")

    if not args.only_embedder:
        print("\n" + "=" * 86)
        print("[2/2] TRAINING MODEL #2: microsoft/deberta-v3-base (LoRA r=16, bf16, T* Calibration, 3 OOD Sets)")
        print("=" * 86)
        nli_report = train_nli_auditor_model(
            settings,
            epochs=args.nli_epochs,
        )
        cal = nli_report["calibration"]
        bm = nli_report["benchmarks"]
        print(
            f"      Saved -> {nli_report['saved_path']} | Best Ep: {nli_report['best_epoch']} | "
            f"Time: {nli_report['training_time_s']}s | Precision: {nli_report['precision']}"
        )
        print(
            f"      Calibration: T*={cal['temperature']} | ECE {cal['ece_before']} -> {cal['ece_after']} | "
            f"Brier {cal['brier_before']} -> {cal['brier_after']}"
        )
        print(f"      RAGTruth Test: Acc={bm['ragtruth_test']['three_class_accuracy']*100:.1f}% | Macro-F1={bm['ragtruth_test']['macro_f1']*100:.1f}% | AUROC={bm['ragtruth_test']['binary_hallucination_auroc']:.4f}")
        print(f"      SciFact OOD:   Acc={bm['scifact_ood']['accuracy']*100:.1f}% | Bin-F1={bm['scifact_ood']['binary_hallucination_f1']*100:.1f}% | AUROC={bm['scifact_ood']['binary_hallucination_auroc']:.4f}")
        print(f"      HaluEval OOD:  Acc={bm['halueval_ood']['accuracy']*100:.1f}% | Bin-F1={bm['halueval_ood']['binary_hallucination_f1']*100:.1f}% | AUROC={bm['halueval_ood']['binary_hallucination_auroc']:.4f}")

    # Export all 7 300-DPI white-background charts when reports are ready
    emb_path = settings.models_dir / "embedder_training_report.json"
    nli_path = settings.models_dir / "nli_training_report.json"
    if emb_path.exists() and nli_path.exists():
        from app.evaluation.report_exporter import (
            plot_05_training_curves_and_confusion,
            plot_06_calibration_and_ood_benchmarks,
            plot_07_base_vs_finetuned_retrieval,
        )

        er = json.loads(emb_path.read_text(encoding="utf-8"))
        nr = json.loads(nli_path.read_text(encoding="utf-8"))
        out_dir = REPO_ROOT / "exports" / "report_bundle"
        plot_05_training_curves_and_confusion(er, nr, out_dir / "05_training_curves_and_nli_confusion.png")
        plot_06_calibration_and_ood_benchmarks(nr, out_dir / "06_calibration_and_ood_benchmarks.png")
        plot_07_base_vs_finetuned_retrieval(er, out_dir / "07_base_vs_finetuned_retrieval.png")
        print(f"\n[OK] Exported training charts 05, 06, 07 to {out_dir}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

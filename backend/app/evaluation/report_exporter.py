"""Print-ready academic report exporter: CSVs, Markdown/LaTeX tables, 300-DPI white-bg PNGs, ZIP."""

from __future__ import annotations

import os
import tempfile
import zipfile
from pathlib import Path

# Ensure Matplotlib uses a writable config/cache dir and non-interactive Agg backend
if not os.environ.get("MPLCONFIGDIR"):
    os.environ["MPLCONFIGDIR"] = str(Path(tempfile.gettempdir()) / "veritrace_mpl")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from app.schemas.evaluation import AblationReport, ConfigSummary

# Colorblind-safe Okabe-Ito inspired publication palette on pure white (#FFFFFF)
_BG_WHITE = "#FFFFFF"
_TEXT_CHARCOAL = "#1E293B"
_TEXT_MUTED = "#475569"
_GRID_GRAY = "#CBD5E1"
_BORDER_GRAY = "#94A3B8"

_BLUE = "#1D4ED8"      # Deep Cobalt
_TEAL = "#0F766E"      # Deep Teal
_AMBER = "#D97706"     # Warm Amber
_ROSE = "#BE123C"      # Crimson Rose
_PURPLE = "#6D28D9"    # Indigo Violet
_SLATE = "#334155"     # Slate Charcoal


def _apply_print_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": _BG_WHITE,
            "axes.facecolor": _BG_WHITE,
            "savefig.facecolor": _BG_WHITE,
            "axes.edgecolor": _BORDER_GRAY,
            "axes.labelcolor": _TEXT_CHARCOAL,
            "text.color": _TEXT_CHARCOAL,
            "xtick.color": _TEXT_CHARCOAL,
            "ytick.color": _TEXT_CHARCOAL,
            "grid.color": _GRID_GRAY,
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
            "font.family": "DejaVu Sans",
            "font.size": 10.5,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "axes.labelweight": "bold",
            "legend.frameon": True,
            "legend.facecolor": _BG_WHITE,
            "legend.edgecolor": _GRID_GRAY,
        }
    )


def _pct(val: float | None) -> str:
    if val is None:
        return "—"
    return f"{val * 100:.1f}%"


def _pct_num(val: float | None) -> float:
    return round(val * 100.0, 2) if val is not None else 0.0


def _build_summary_dataframe(report: AblationReport) -> pd.DataFrame:
    rows = []
    for s in report.summaries:
        rows.append(
            {
                "config_name": s.config_name,
                "display_name": s.display_name,
                "questions": s.question_count,
                "recall_at_5_pct": round(s.recall_at_5 * 100, 2) if s.recall_at_5 is not None else None,
                "precision_at_5_pct": round(s.precision_at_5 * 100, 2) if s.precision_at_5 is not None else None,
                "mrr_pct": round(s.mrr * 100, 2) if s.mrr is not None else None,
                "ndcg_at_5_pct": round(s.ndcg_at_5 * 100, 2) if s.ndcg_at_5 is not None else None,
                "token_f1_pct": round(s.token_f1 * 100, 2),
                "rouge_l_pct": round(s.rouge_l_f1 * 100, 2),
                "semantic_similarity_pct": round(s.semantic_similarity * 100, 2),
                "answer_accuracy_pct": round(s.answer_accuracy * 100, 2),
                "faithfulness_pct": round(s.faithfulness_score * 100, 2),
                "hallucination_rate_pct": round(s.hallucination_rate * 100, 2),
                "abstention_accuracy_pct": (
                    round(s.abstention_accuracy * 100, 2)
                    if s.abstention_accuracy is not None
                    else None
                ),
                "self_correction_recovery_pct": (
                    round(s.self_correction_recovery_rate * 100, 2)
                    if s.self_correction_recovery_rate is not None
                    else None
                ),
                "self_correction_triggers": s.self_correction_triggers,
                "crag_rewrite_triggers": s.crag_rewrite_triggers,
                "mean_cohens_kappa": s.mean_cohens_kappa,
                "mean_verifier_agreement_pct": (
                    round(s.mean_verifier_agreement * 100, 2)
                    if s.mean_verifier_agreement is not None
                    else None
                ),
                "mean_latency_s": s.mean_latency_s,
                "p95_latency_s": s.p95_latency_s,
                "mean_tokens_per_query": s.mean_tokens_per_query,
            }
        )
    return pd.DataFrame(rows)


def _build_per_question_dataframe(report: AblationReport) -> pd.DataFrame:
    rows = []
    for r in report.results:
        rows.append(
            {
                "config_name": r.config_name,
                "question_id": r.question_id,
                "category": r.category,
                "is_unanswerable": r.is_unanswerable,
                "recall_at_5": r.retrieval_metrics.recall_at_5,
                "precision_at_5": r.retrieval_metrics.precision_at_5,
                "mrr": r.retrieval_metrics.mrr,
                "ndcg_at_5": r.retrieval_metrics.ndcg_at_5,
                "token_f1": r.token_f1,
                "rouge_l_f1": r.rouge_l_f1,
                "semantic_similarity": r.semantic_similarity,
                "answer_accuracy": r.answer_accuracy,
                "faithfulness_score": r.faithfulness_score,
                "hallucination_rate": r.hallucination_rate,
                "abstention_correct": r.abstention_correct,
                "self_correction_triggered": r.self_correction_triggered,
                "crag_rewrite_triggered": r.crag_rewrite_triggered,
                "latency_s": r.latency_s,
                "total_tokens": r.total_tokens,
                "question": r.question,
                "generated_answer": r.generated_answer,
            }
        )
    return pd.DataFrame(rows)


def _render_markdown_tables(report: AblationReport) -> str:
    lines: list[str] = [
        "# VeriTrace Quantitative Ablation Benchmark Report",
        "",
        f"- **Run ID:** `{report.run_id}`",
        f"- **Generated:** `{report.created_at}`",
        f"- **Benchmark Size:** {report.dataset_size} questions",
        f"- **Models:** Fast = `{report.model_fast}`, Judge = `{report.model_strong}`",
        "",
        "## Table 1: End-to-End Generation, Faithfulness & Efficiency Ablation",
        "",
        "| Configuration | Answer Accuracy | Faithfulness | Hallucination Rate | Abstention Acc. | Token F1 | ROUGE-L | Semantic Sim. | Mean Latency (s) | Mean Tokens |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for s in report.summaries:
        lines.append(
            f"| **{s.display_name}** | {_pct(s.answer_accuracy)} | {_pct(s.faithfulness_score)} | "
            f"{_pct(s.hallucination_rate)} | {_pct(s.abstention_accuracy)} | {_pct(s.token_f1)} | "
            f"{_pct(s.rouge_l_f1)} | {_pct(s.semantic_similarity)} | {s.mean_latency_s:.2f}s | {s.mean_tokens_per_query:.0f} |"
        )

    rag_summaries = [s for s in report.summaries if s.config_name != "plain_llm"]
    if rag_summaries:
        lines.extend(
            [
                "",
                "## Table 2: Retrieval Quality Ablation (Top-5 Chunks)",
                "",
                "| Configuration | Recall@5 | Precision@5 | MRR | NDCG@5 | CRAG Rewrites | Self-Correction Triggers |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for s in rag_summaries:
            lines.append(
                f"| **{s.display_name}** | {_pct(s.recall_at_5)} | {_pct(s.precision_at_5)} | "
                f"{_pct(s.mrr)} | {_pct(s.ndcg_at_5)} | {s.crag_rewrite_triggers} | {s.self_correction_triggers} |"
            )

    lines.extend(
        [
            "",
            "## Table 3: Per-Category Accuracy Breakdown",
            "",
            "| Configuration | Single-Hop | Numerical Exact | Multi-Hop | Unanswerable Trap |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ]
    )
    for s in report.summaries:
        lines.append(
            f"| **{s.display_name}** | {_pct(s.category_accuracy.get('single_hop'))} | "
            f"{_pct(s.category_accuracy.get('numerical_exact'))} | "
            f"{_pct(s.category_accuracy.get('multi_hop'))} | "
            f"{_pct(s.category_accuracy.get('unanswerable_trap'))} |"
        )

    return "\n".join(lines) + "\n"


def _latex_pct(val: float | None) -> str:
    if val is None:
        return "--"
    return f"{val * 100:.1f}\\%"


def _render_latex_tables(report: AblationReport) -> str:
    rows_main = []
    for s in report.summaries:
        name = s.display_name.replace("&", "\\&")
        rows_main.append(
            f"{name} & {_latex_pct(s.answer_accuracy)} & {_latex_pct(s.faithfulness_score)} & "
            f"{_latex_pct(s.hallucination_rate)} & {_latex_pct(s.abstention_accuracy)} & "
            f"{_latex_pct(s.semantic_similarity)} & {s.mean_latency_s:.2f}s & {s.mean_tokens_per_query:.0f} \\\\"
        )

    rag_rows = []
    for s in report.summaries:
        if s.config_name == "plain_llm":
            continue
        name = s.display_name.replace("&", "\\&")
        rag_rows.append(
            f"{name} & {_latex_pct(s.recall_at_5)} & {_latex_pct(s.precision_at_5)} & "
            f"{_latex_pct(s.mrr)} & {_latex_pct(s.ndcg_at_5)} \\\\"
        )

    return (
        "% Requires \\usepackage{booktabs}\n"
        "\\begin{table}[htbp]\n"
        "\\centering\n"
        "\\caption{VeriTrace End-to-End Ablation Study across "
        f"{report.dataset_size} Benchmark Questions}}\n"
        "\\label{tab:veritrace_ablation}\n"
        "\\begin{tabular}{lccccccc}\n"
        "\\toprule\n"
        "Configuration & Accuracy & Faithfulness & Halluc. Rate & Abstention & Sem. Sim. & Latency & Tokens \\\\\n"
        "\\midrule\n"
        + "\n".join(rows_main)
        + "\n\\bottomrule\n"
        "\\end{tabular}\n"
        "\\end{table}\n\n"
        "\\begin{table}[htbp]\n"
        "\\centering\n"
        "\\caption{VeriTrace Retrieval Ablation Metrics (Top-5 Context Window)}\n"
        "\\label{tab:veritrace_retrieval}\n"
        "\\begin{tabular}{lcccc}\n"
        "\\toprule\n"
        "Configuration & Recall@5 & Precision@5 & MRR & NDCG@5 \\\\\n"
        "\\midrule\n"
        + "\n".join(rag_rows)
        + "\n\\bottomrule\n"
        "\\end{tabular}\n"
        "\\end{table}\n"
    )


def _plot_01_accuracy_faithfulness(summaries: list[ConfigSummary], out_path: Path) -> None:
    _apply_print_style()
    labels = [s.display_name for s in summaries]
    x = np.arange(len(labels))
    width = 0.25

    acc = [_pct_num(s.answer_accuracy) for s in summaries]
    faith = [_pct_num(s.faithfulness_score) for s in summaries]
    sim = [_pct_num(s.semantic_similarity) for s in summaries]

    fig, ax = plt.subplots(figsize=(12.2, 5.9), dpi=300)
    width = 0.27
    b1 = ax.bar(x - width, acc, width, label="Answer Accuracy (%)", color=_BLUE, edgecolor="#FFFFFF", linewidth=0.9)
    b2 = ax.bar(x, faith, width, label="Faithfulness (%)", color=_TEAL, edgecolor="#FFFFFF", linewidth=0.9)
    b3 = ax.bar(x + width, sim, width, label="Semantic Similarity (%)", color=_AMBER, edgecolor="#FFFFFF", linewidth=0.9)

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2.0, h),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.3,
                fontweight="bold",
                color=_TEXT_CHARCOAL,
            )

    ax.set_title("Ablation Study: Answer Accuracy, Faithfulness & Semantic Similarity", pad=28)
    ax.set_ylabel("Score (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontweight="bold")
    ax.set_ylim(0, 114)
    ax.yaxis.grid(True, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.09), ncol=3, frameon=True)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, facecolor=_BG_WHITE, bbox_inches="tight")
    plt.close(fig)


def _plot_02_hallucination_abstention(summaries: list[ConfigSummary], out_path: Path) -> None:
    _apply_print_style()
    labels = [s.display_name for s in summaries]
    x = np.arange(len(labels))
    width = 0.34

    hall = [_pct_num(s.hallucination_rate) for s in summaries]
    abstain = [_pct_num(s.abstention_accuracy) for s in summaries]

    fig, ax = plt.subplots(figsize=(10.2, 5.5), dpi=300)
    b1 = ax.bar(x - width / 2, hall, width, label="Hallucination Rate (%) — Lower is Better", color=_ROSE, edgecolor="#FFFFFF")
    b2 = ax.bar(x + width / 2, abstain, width, label="Unanswerable Abstention Acc. (%) — Higher is Better", color=_TEAL, edgecolor="#FFFFFF")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2.0, h),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.8,
                fontweight="bold",
                color=_TEXT_CHARCOAL,
            )

    ax.set_title("Hallucination Reduction vs. Calibrated Abstention Accuracy", pad=28)
    ax.set_ylabel("Percentage (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontweight="bold")
    ax.set_ylim(0, 114)
    ax.yaxis.grid(True, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.09), ncol=2, frameon=True)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, facecolor=_BG_WHITE, bbox_inches="tight")
    plt.close(fig)


def _plot_03_retrieval_ablation(summaries: list[ConfigSummary], out_path: Path) -> None:
    _apply_print_style()
    rag_only = [s for s in summaries if s.config_name != "plain_llm"]
    if not rag_only:
        rag_only = summaries

    labels = [s.display_name for s in rag_only]
    x = np.arange(len(labels))
    width = 0.24

    recall = [_pct_num(s.recall_at_5) for s in rag_only]
    mrr = [_pct_num(s.mrr) for s in rag_only]
    ndcg = [_pct_num(s.ndcg_at_5) for s in rag_only]

    fig, ax = plt.subplots(figsize=(10.8, 5.6), dpi=300)
    width = 0.27
    b1 = ax.bar(x - width, recall, width, label="Recall@5 (%)", color=_BLUE, edgecolor="#FFFFFF")
    b2 = ax.bar(x, mrr, width, label="MRR (%)", color=_PURPLE, edgecolor="#FFFFFF")
    b3 = ax.bar(x + width, ndcg, width, label="NDCG@5 (%)", color=_TEAL, edgecolor="#FFFFFF")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2.0, h),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.8,
                fontweight="bold",
                color=_TEXT_CHARCOAL,
            )

    ax.set_title("Retrieval Quality Ablation: Recall@5, MRR & NDCG@5", pad=28)
    ax.set_ylabel("Retrieval Score (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontweight="bold")
    ax.set_ylim(0, 114)
    ax.yaxis.grid(True, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.09), ncol=3, frameon=True)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, facecolor=_BG_WHITE, bbox_inches="tight")
    plt.close(fig)


def _plot_04_accuracy_latency_tradeoff(summaries: list[ConfigSummary], out_path: Path) -> None:
    _apply_print_style()
    palette = [_SLATE, _AMBER, _BLUE, _PURPLE, "#0D9488", "#059669"]

    fig, ax = plt.subplots(figsize=(9.4, 5.6), dpi=300)
    xs = [s.mean_latency_s for s in summaries]
    ys = [_pct_num(s.answer_accuracy) for s in summaries]

    # Compute Pareto-efficient frontier (higher accuracy at lower/equal latency)
    pts = sorted(zip(xs, ys, summaries), key=lambda p: (p[0], -p[1]))
    frontier_x: list[float] = []
    frontier_y: list[float] = []
    best_y = -1.0
    for px, py, _ in pts:
        if py > best_y:
            best_y = py
            frontier_x.append(px)
            frontier_y.append(py)

    if len(frontier_x) >= 2:
        ax.plot(
            frontier_x,
            frontier_y,
            linestyle="--",
            linewidth=1.6,
            color=_TEAL,
            alpha=0.8,
            label="Pareto Frontier",
            zorder=2,
        )

    # Config-keyed annotation offsets with leader lines to eliminate any overlap or border clipping
    smart_offsets: dict[str, tuple[int, int, str]] = {
        "hybrid_rerank_rag": (16, 20, "left"),
        "plain_llm": (18, 4, "left"),
        "naive_rag": (14, -30, "left"),
        "veritrace_full": (-14, -36, "right"),
        "veritrace_finetuned": (-16, 22, "right"),
        "crag_rag": (0, -34, "center"),
    }
    fallback_offsets = [(12, 16, "left"), (12, -28, "left"), (-12, 16, "right"), (-12, -28, "right")]
    for idx, s in enumerate(summaries):
        color = palette[idx % len(palette)]
        px = s.mean_latency_s
        py = _pct_num(s.answer_accuracy)
        size = 110 + min(260, s.mean_tokens_per_query / 18.0)
        ax.scatter(
            px,
            py,
            s=size,
            color=color,
            edgecolors="#FFFFFF",
            linewidths=1.5,
            zorder=4,
            label=f"{s.display_name} ({s.mean_tokens_per_query:.0f} tok)",
        )
        dx, dy, ha = smart_offsets.get(s.config_name, fallback_offsets[idx % len(fallback_offsets)])
        ax.annotate(
            f"{s.display_name}\n({py:.1f}%, {px:.2f}s)",
            xy=(px, py),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            va="center",
            fontsize=8.3,
            fontweight="bold",
            color=_TEXT_CHARCOAL,
            arrowprops={"arrowstyle": "-", "color": _BORDER_GRAY, "lw": 0.9},
            bbox={"boxstyle": "round,pad=0.28", "facecolor": "#F8FAFC", "edgecolor": _GRID_GRAY, "alpha": 0.97},
            zorder=5,
        )

    ax.set_title("Quality vs. Latency Trade-Off & Pareto Frontier", pad=16)
    ax.set_xlabel("Mean Query Latency (seconds)")
    ax.set_ylabel("Answer Accuracy (%)")
    max_x = max(xs) if xs else 5.0
    ax.set_xlim(left=-0.6, right=max(1.5, max_x * 1.18))
    ax.set_ylim(bottom=60 if min(ys) >= 75 else 0, top=112)
    ax.grid(True, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", fontsize=8.5, frameon=True)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, facecolor=_BG_WHITE, bbox_inches="tight")
    plt.close(fig)


def plot_05_training_curves_and_confusion(
    embedder_report: dict[str, object],
    nli_report: dict[str, object],
    out_path: Path,
) -> None:
    """300-DPI pure white chart: Loss curves for both PyTorch models + 3x3 NLI confusion matrix."""
    _apply_print_style()
    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.9), dpi=300)

    # Panel 1: BGE-small Contrastive Retrieval Loss Curve
    ax1 = axes[0]
    emb_epochs = embedder_report.get("epochs", [])
    if isinstance(emb_epochs, list) and emb_epochs:
        xs = [int(e["epoch"]) for e in emb_epochs]
        tr_loss = [float(e["train_loss"]) for e in emb_epochs]
        va_loss = [float(e["val_loss"]) for e in emb_epochs]
        ax1.plot(xs[1:] if len(xs) > 1 else xs, tr_loss[1:] if len(tr_loss) > 1 else tr_loss,
                 marker="o", linewidth=2.2, color=_BLUE, label="Train Loss (batch)")
        ax1.plot(xs, va_loss, marker="s", linewidth=2.2, color=_TEAL, linestyle="--", label="Val Loss (full pool)")
        best_ep = int(embedder_report.get("best_epoch", 0))
        ax1.axvline(best_ep, color=_AMBER, linestyle=":", linewidth=1.4, label=f"Best Epoch ({best_ep})")
    ax1.set_title("Model #1: BGE-small\nContrastive Retrieval Loss", pad=12, fontsize=11.5)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("InfoNCE Loss")
    ax1.grid(True, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="best", fontsize=8.2)

    # Panel 2: Local NLI Verifier Train/Val Loss + Macro-F1
    ax2 = axes[1]
    nli_epochs = nli_report.get("epochs", [])
    if isinstance(nli_epochs, list) and nli_epochs:
        xs2 = [int(e["epoch"]) for e in nli_epochs]
        tr2 = [float(e["train_loss"]) for e in nli_epochs]
        va2 = [float(e["val_loss"]) for e in nli_epochs]
        f1s = [float(e["val_macro_f1"]) * 100.0 for e in nli_epochs]
        l1 = ax2.plot(xs2, tr2, marker="o", linewidth=2.2, color=_BLUE, label="Train Loss")
        l2 = ax2.plot(xs2, va2, marker="s", linewidth=2.2, color=_ROSE, linestyle="--", label="Val Loss")
        ax2_r = ax2.twinx()
        l3 = ax2_r.plot(xs2, f1s, marker="^", linewidth=2.0, color=_TEAL, label="Val Macro-F1 (%)")
        ax2_r.set_ylabel("Val Macro-F1 (%)", color=_TEAL, fontsize=10, fontweight="bold")
        ax2_r.tick_params(axis="y", labelcolor=_TEAL)
        ax2_r.set_ylim(0, 108)
        ax2_r.spines["top"].set_visible(False)
        lines = l1 + l2 + l3
        ax2.legend(lines, [l.get_label() for l in lines], loc="lower left", fontsize=7.8)
    ax2.set_title("Model #2: MiniLM-L6 NLI\nTraining Loss & Val Macro-F1", pad=12, fontsize=11.5)
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Weighted Cross-Entropy")
    ax2.grid(True, zorder=0)
    ax2.spines["top"].set_visible(False)

    # Panel 3: 3x3 Held-Out Validation Confusion Matrix
    ax3 = axes[2]
    raw_cm = nli_report.get("confusion_matrix", [[0, 0, 0], [0, 0, 0], [0, 0, 0]])
    cm = np.asarray(raw_cm, dtype=float)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm, np.where(row_sums == 0, 1.0, row_sums))
    im = ax3.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0, aspect="auto")
    short_labels = ["Supported", "Partial", "Unsupported"]
    ax3.set_xticks([0, 1, 2])
    ax3.set_yticks([0, 1, 2])
    ax3.set_xticklabels(short_labels, fontsize=9, fontweight="bold")
    ax3.set_yticklabels(short_labels, fontsize=9, fontweight="bold")
    ax3.set_xlabel("Predicted Label")
    ax3.set_ylabel("True Label")
    best_acc = float(nli_report.get("best_accuracy", 0.0)) * 100.0
    best_f1 = float(nli_report.get("best_macro_f1", 0.0)) * 100.0
    ax3.set_title(f"NLI 3×3 Confusion Matrix\n(Acc {best_acc:.1f}% | Macro-F1 {best_f1:.1f}%)", pad=12, fontsize=11.5)
    for i in range(3):
        for j in range(3):
            count_val = int(cm[i, j])
            pct_val = cm_norm[i, j] * 100.0
            txt_color = "#FFFFFF" if cm_norm[i, j] > 0.55 else _TEXT_CHARCOAL
            ax3.text(
                j, i, f"{count_val}\n({pct_val:.0f}%)",
                ha="center", va="center", color=txt_color, fontsize=9.2, fontweight="bold"
            )
    cbar = fig.colorbar(im, ax=ax3, fraction=0.046, pad=0.04)
    cbar.set_label("Row Recall", fontsize=8.5)

    fig.suptitle(
        "VeriTrace v2.0 — Real PyTorch Fine-Tuning Curves & Local NLI Validation Matrix",
        fontsize=13.5, fontweight="bold", color=_TEXT_CHARCOAL, y=1.03
    )
    fig.tight_layout(w_pad=3.2)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, facecolor=_BG_WHITE, bbox_inches="tight")
    plt.close(fig)


def plot_06_base_vs_finetuned_retrieval(
    embedder_report: dict[str, object],
    out_path: Path,
) -> None:
    """300-DPI pure white chart comparing Base BGE-small vs Fine-Tuned BGE-small on val split."""
    _apply_print_style()
    base = embedder_report.get("base_metrics", {}) or {}
    ft = embedder_report.get("finetuned_metrics", {}) or {}
    assert isinstance(base, dict) and isinstance(ft, dict)

    metrics = [
        ("Recall@1", float(base.get("recall_at_1", 0.0)) * 100.0, float(ft.get("recall_at_1", 0.0)) * 100.0),
        ("Recall@5", float(base.get("recall_at_5", 0.0)) * 100.0, float(ft.get("recall_at_5", 0.0)) * 100.0),
        ("MRR@5", float(base.get("mrr_at_5", 0.0)) * 100.0, float(ft.get("mrr_at_5", 0.0)) * 100.0),
        ("NDCG@5", float(base.get("ndcg_at_5", 0.0)) * 100.0, float(ft.get("ndcg_at_5", 0.0)) * 100.0),
    ]

    labels = [m[0] for m in metrics]
    base_vals = [m[1] for m in metrics]
    ft_vals = [m[2] for m in metrics]
    x = np.arange(len(labels))
    width = 0.34

    fig, ax = plt.subplots(figsize=(9.6, 5.2), dpi=300)
    b1 = ax.bar(x - width / 2, base_vals, width, label="Base BAAI/bge-small-en-v1.5", color=_SLATE, edgecolor="#FFFFFF")
    b2 = ax.bar(x + width / 2, ft_vals, width, label="Fine-Tuned VeriTrace BGE-small", color=_TEAL, edgecolor="#FFFFFF")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2.0, h),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.8,
                fontweight="bold",
                color=_TEXT_CHARCOAL,
            )

    for idx, (_lbl, bv, fv) in enumerate(metrics):
        delta = fv - bv
        top_y = max(bv, fv) + 11.5
        sign = "+" if delta >= 0 else ""
        color = _TEAL if delta >= 0 else _ROSE
        ax.text(
            idx, top_y, f"{sign}{delta:.1f} pp",
            ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=color
        )

    ax.set_title("Domain Adaptation Lift: Base vs. Fine-Tuned BGE-small (Held-Out Validation Split)", pad=28)
    ax.set_ylabel("Retrieval Score (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontweight="bold")
    ax.set_ylim(0, 120)
    ax.yaxis.grid(True, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.09), ncol=2, frameon=True)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, facecolor=_BG_WHITE, bbox_inches="tight")
    plt.close(fig)


def export_report_bundle(
    report: AblationReport,
    export_dir: Path,
    *,
    models_dir: Path | None = None,
) -> tuple[list[Path], Path]:
    """Generate all print-ready CSV, Markdown, LaTeX, 300-DPI PNGs, and a downloadable ZIP."""
    export_dir.mkdir(parents=True, exist_ok=True)

    summary_csv = export_dir / "ablation_summary.csv"
    per_q_csv = export_dir / "per_question_results.csv"
    tables_md = export_dir / "report_tables.md"
    tables_tex = export_dir / "report_tables.tex"

    chart_01 = export_dir / "01_ablation_accuracy_faithfulness.png"
    chart_02 = export_dir / "02_hallucination_and_abstention.png"
    chart_03 = export_dir / "03_retrieval_ablation.png"
    chart_04 = export_dir / "04_accuracy_vs_latency_tradeoff.png"

    _build_summary_dataframe(report).to_csv(summary_csv, index=False)
    _build_per_question_dataframe(report).to_csv(per_q_csv, index=False)
    tables_md.write_text(_render_markdown_tables(report), encoding="utf-8")
    tables_tex.write_text(_render_latex_tables(report), encoding="utf-8")

    _plot_01_accuracy_faithfulness(report.summaries, chart_01)
    _plot_02_hallucination_abstention(report.summaries, chart_02)
    _plot_03_retrieval_ablation(report.summaries, chart_03)
    _plot_04_accuracy_latency_tradeoff(report.summaries, chart_04)

    asset_paths = [
        summary_csv,
        per_q_csv,
        tables_md,
        tables_tex,
        chart_01,
        chart_02,
        chart_03,
        chart_04,
    ]

    # Include v2.0 PyTorch training charts when training reports exist
    resolved_models_dir = models_dir or (export_dir.parent.parent / "storage" / "models")
    emb_report_path = resolved_models_dir / "embedder_training_report.json"
    nli_report_path = resolved_models_dir / "nli_training_report.json"
    if emb_report_path.exists() and nli_report_path.exists():
        import json as _json

        emb_report = _json.loads(emb_report_path.read_text(encoding="utf-8"))
        nli_report = _json.loads(nli_report_path.read_text(encoding="utf-8"))
        chart_05 = export_dir / "05_training_curves_and_nli_confusion.png"
        chart_06 = export_dir / "06_base_vs_finetuned_retrieval.png"
        plot_05_training_curves_and_confusion(emb_report, nli_report, chart_05)
        plot_06_base_vs_finetuned_retrieval(emb_report, chart_06)
        asset_paths.extend([chart_05, chart_06])

    zip_path = export_dir.parent / "veritrace_report_assets.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for asset in asset_paths:
            zf.write(asset, arcname=f"veritrace_report_bundle/{asset.name}")

    return asset_paths, zip_path

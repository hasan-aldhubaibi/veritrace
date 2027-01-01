# VeriTrace v2.0 — Self-Correcting Agentic RAG & Hallucination-Auditing Workbench

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-fp16%20Fine--Tuning-EE4C2C?logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-SSE%20Streaming-009688?logo=fastapi&logoColor=white)
![Google GenAI](https://img.shields.io/badge/Google%20GenAI-google--genai%20SDK-4285F4?logo=google&logoColor=white)
![React](https://img.shields.io/badge/React%2018-6--Tab%20Research%20Workbench-61DAFB?logo=react&logoColor=black)
![ChromaDB](https://img.shields.io/badge/Retrieval-BGE%20%2B%20BM25%20%2B%20RRF-6D28D9)

**VeriTrace v2.0** is a production-grade, glass-box **Self-Correcting Agentic RAG & Hallucination-Auditing Workbench** featuring **real locally fine-tuned PyTorch models** (4GB VRAM safe), **Dual-Verifier Consensus** (`Cohen's Kappa κ`), a **6-tab matte Soft Obsidian research UI**, and a reproducible **6-Configuration Quantitative Evaluation & Ablation Lab** (150 total benchmark runs).

---

## Architecture: 7-Stage Self-Correcting Agentic RAG Pipeline

```mermaid
flowchart TD
    Q["User Query + Runtime PipelineConfig"] --> CF["Optional Multi-Turn Coreference Rewriter"]
    CF --> S1["Stage 1: Adaptive Query Router & Multi-Hop Decomposer<br/>(Structured JSON via Gemini)"]
    S1 --> S2["Stage 2: Hybrid Retrieval & Reciprocal Rank Fusion<br/>(Base / Fine-Tuned BGE Dense + Okapi BM25, RRF k=60)"]
    S2 --> S3["Stage 3: Cross-Encoder Neural Reranker<br/>(BAAI/bge-reranker-base + Sigmoid Calibration, Top-20 → Top-5)"]
    S3 --> S4["Stage 4: Corrective RAG (CRAG) Relevance Grader<br/>(RELEVANT / AMBIGUOUS / IRRELEVANT)"]
    S4 -->|"Sufficiency < 0.60 & Retry < Max"| RW["CRAG Corrective Query Rewriter"]
    RW --> S2
    S4 -->|"Sufficiency >= 0.60 or Post-Retry"| S5["Stage 5: Grounded Cited Generator<br/>(Strict Citations / Abstention / Hybrid Fallback)"]
    S5 --> S6["Stage 6: Dual-Verifier Consensus Auditor<br/>(Gemini LLM + Local Fine-Tuned PyTorch NLI, Cohen's κ)"]
    S6 -->|"Hallucination Rate > 0.15 or Unsupported > 0"| S7["Stage 7: Self-Correction Regeneration Pass<br/>(Prune/Fix Unsupported Claims + Re-Audit)"]
    S7 --> OUT["Verified Glass-Box Response + Before/After Diff<br/>(Streamed Live via SSE)"]
    S6 -->|"0 Unsupported & Rate <= 0.15"| OUT
```

---

## 6-Tab Research Workbench (Smooth Matte `Soft Obsidian` UI)

| Tab | Capabilities |
| :--- | :--- |
| **1. Workbench** | Live 7-stage SSE trace stepper, `AbortController`-backed Stop button (`Cancelled by user`), Grounding Policy switch (`Strict Doc` vs `Hybrid Assistant` amber fallback), `Base vs Fine-Tuned Embeddings`, `Dual Consensus / Local NLI / Gemini` auditor selector, Cohen's $\kappa$ pill, KaTeX math rendering, claim-to-quote highlighting, Stage 7 diff, SQLite **Recent Runs** history drawer, and multi-turn coreference rewriting. |
| **2. Live Arena** | Concurrently streams **Plain LLM**, **Naive RAG**, and **VeriTrace Full + Fine-Tuned (Dual Consensus)** side-by-side with live KPI strips and a single **Stop All** control. |
| **3. Training Studio** | Displays real PyTorch training/validation loss curves, 3×3 NLI Confusion Matrix heatmap, Base vs. Fine-Tuned Lift cards, live SSE **"Re-Train Models on Current Corpus"**, and an interactive **&lt;50ms Local NLI Sandbox** (zero API calls). |
| **4. Knowledge Graph** | Interactive SVG concept map with zoom/search, color-coded document clusters, cross-document bridge highlights, source chunk snippets, and one-click **"Query This Concept in Workbench"**. |
| **5. Ablation Lab** | Reproducible **6-configuration** benchmark runner with SQLite disk cache resume, live SSE progress bar, Cohen's $\kappa$ telemetry, 4 interactive Recharts visualizations, expandable per-question audit table, and one-click **ZIP report exporter**. |
| **6. Retrieval Explorer** | **4-column** side-by-side comparison (**Base Dense** vs **Fine-Tuned Dense** vs **BM25 Sparse** vs **Hybrid RRF + Rerank**) plus semantic vs fixed chunk boundary viewer. |

Includes **6 smooth, low-glare surface themes** (`Soft Obsidian` default `#0B0C0F`/`#12141A`/`#161922`, `Warm Charcoal`, `Deep Graphite`, `Midnight Forest`, `Nordic Light`, `Warm Paper`) and **6 muted accent swatches** (`Soft Indigo` default).

---

## Custom Model Fine-Tuning (Contrastive Retrieval & Local NLI Hallucination Classifier)

Built with **strict zero data leakage** against all 25 questions and ground-truth answers in `data/benchmark/eval_dataset.json` (`backend/app/training/dataset_builder.py`):
- **Retrieval Contrastive Dataset:** **150 triplets** (`train=121`, `val=29`, BM25 hard negatives, `max_eval_sim=0.5217`).
- **3-Class NLI Claim Dataset:** **225 balanced pairs** (`train=180`, `val=45`, `SUPPORTED=76`, `PARTIALLY_SUPPORTED=76`, `UNSUPPORTED=73`, **4 candidates rejected for leakage**).

| Model | Task & Loss | Hardware & Time | Before (Base) | After (Fine-Tuned) |
| :--- | :--- | :--- | :--- | :--- |
| **Model #1:** `BAAI/bge-small-en-v1.5` | Contrastive Retrieval (`MultipleNegativesRankingLoss`, hard negatives) | RTX 3050 fp16 AMP (`18.92s`) | R@1 `82.8%` · MRR@5 `91.4%` · NDCG@5 `93.6%` · Loss `1.1203` | **R@1 `100.0%` (+17.2 pp)** · **MRR@5 `100.0%` (+8.6 pp)** · **NDCG@5 `100.0%` (+6.4 pp)** · Loss `0.1105` |
| **Model #2:** `cross-encoder/ms-marco-MiniLM-L-6-v2` | 3-Class Hallucination NLI (`CrossEntropyLoss`, class-weighted, focused evidence window) | RTX 3050 fp16 AMP (`18.42s`) | Random 3-class baseline (`33.3%` Acc) | **Val Acc `57.8%`** · **Macro-F1 `54.2%`** · CM `[[12,1,2],[2,11,2],[6,6,3]]` (`<50ms` local CUDA inference) |

> **Research Insight:** The tiny 22M-param NLI model excels at entailment (`80%` Supported recall) and partial extrapolation (`73%` Partial recall), while subtle numeric/entity swaps remain hard (`20%` Unsupported recall). Pairing it with Gemini inside **Dual-Verifier Consensus** achieved **Cohen's $\kappa = 0.56$** (**78.2% agreement**) and caught a claim that triggered Stage 7 Self-Correction with **100.0% recovery rate**.

![PyTorch Fine-Tuning Curves & Local NLI Confusion Matrix](exports/report_bundle/05_training_curves_and_nli_confusion.png)
![Base vs. Fine-Tuned BGE-small Retrieval Lift](exports/report_bundle/06_base_vs_finetuned_retrieval.png)

---

## Quantitative Benchmark Results (25 Questions × 6 Configurations = 150 Runs)

Run ID: `run_090c1e7593` (configs 1–5 reused cleanly via SQLite cache `storage/eval_cache.db`; Config #6 `veritrace_finetuned` ran live on `gemini-3.1-flash-lite` with Fine-Tuned `BGE-small` + Dual-Verifier Consensus).

### Table 1: End-to-End Generation, Faithfulness & Efficiency Ablation

| Configuration | Answer Accuracy | Faithfulness | Hallucination Rate | Abstention Acc. | Token F1 | ROUGE-L | Semantic Sim. | Mean Latency (s) | Mean Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Plain LLM** | 92.5% | 89.2% | 10.1% | 60.0% | 32.5% | 26.3% | 85.6% | 5.00s | 299 |
| **Naive RAG** | 90.0% | 99.5% | 0.0% | 100.0% | 47.9% | 44.4% | 87.3% | 4.42s | 1895 |
| **Hybrid + Rerank** | 100.0% | 100.0% | 0.0% | 100.0% | 50.3% | 44.9% | 89.3% | 2.42s | 2493 |
| **CRAG + Audit** | 100.0% | 100.0% | 0.0% | 100.0% | 50.9% | 45.9% | 89.8% | 28.96s | 10877 |
| **VeriTrace Full** | 97.5% | 100.0% | 0.0% | 100.0% | 49.9% | 45.7% | 88.8% | 25.12s | 10656 |
| **VeriTrace + FT** | 97.5% | 100.0% | 0.0% | 100.0% | 50.8% | **46.6%** | 88.9% | 24.04s | 11251 |

### Table 2: Retrieval Quality Ablation (Top-5 Chunks)

| Configuration | Recall@5 | Precision@5 | MRR | NDCG@5 | CRAG Rewrites | Self-Corr. Triggers | Recovery Rate | Cohen's κ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Naive RAG** | 94.6% | 47.0% | 92.5% | 73.8% | 0 | 0 | — | — |
| **Hybrid + Rerank** | 100.0% | 34.0% | 100.0% | 90.6% | 0 | 0 | — | — |
| **CRAG + Audit** | 100.0% | 34.0% | 100.0% | 90.8% | 21 | 0 | — | — |
| **VeriTrace Full** | 98.8% | 32.0% | 100.0% | 90.9% | 21 | 0 | — | — |
| **VeriTrace + FT** | 98.8% | 32.0% | 100.0% | **91.3%** | 23 | **1** | **100.0%** | **0.56** (78.2%) |

### Table 3: Per-Category Accuracy Breakdown

| Configuration | Single-Hop | Numerical Exact | Multi-Hop | Unanswerable Trap |
| :--- | :---: | :---: | :---: | :---: |
| **Plain LLM** | 100.0% | 75.0% | 100.0% | 60.0% |
| **Naive RAG** | 93.8% | 100.0% | 75.0% | 100.0% |
| **Hybrid + Rerank** | 100.0% | 100.0% | 100.0% | 100.0% |
| **CRAG + Audit** | 100.0% | 100.0% | 100.0% | 100.0% |
| **VeriTrace Full** | 100.0% | 100.0% | 91.7% | 100.0% |
| **VeriTrace + FT** | 100.0% | 100.0% | 91.7% | 100.0% |

### Publication-Ready 300-DPI Charts

![Ablation Accuracy, Faithfulness & Semantic Similarity](exports/report_bundle/01_ablation_accuracy_faithfulness.png)
![Hallucination Reduction vs. Calibrated Abstention](exports/report_bundle/02_hallucination_and_abstention.png)
![Retrieval Quality Ablation: Recall@5, MRR & NDCG@5](exports/report_bundle/03_retrieval_ablation.png)
![Quality vs. Latency Trade-Off & Pareto Frontier](exports/report_bundle/04_accuracy_vs_latency_tradeoff.png)

---

## Setup & Reproduction (Ubuntu Linux / 4GB VRAM Friendly)

```bash
# 1. Configure API key
cp .env.example .env   # Set GEMINI_API_KEY=<your_key>

# 2. Install dependencies
python3 -m venv backend/.venv
backend/.venv/bin/pip install -r backend/requirements.txt
cd frontend && npm install && cd ..

# 3. Train both custom PyTorch models locally (zero-leakage, fp16 AMP)
backend/.venv/bin/python scripts/train_models.py

# 4. Run all automated backend tests (16/16 passing)
PYTHONPATH=backend backend/.venv/bin/pytest -v backend/tests

# 5. Run the 6-configuration quantitative benchmark & export all 6 PNG charts + CSV/MD/LaTeX
backend/.venv/bin/python scripts/run_benchmark.py --questions 25 --configs all --export-dir exports/report_bundle

# 6. Regenerate the print-ready A4 university report PDF
backend/.venv/bin/python scripts/generate_university_report.py

# 7. Launch the interactive 6-tab web workbench (FastAPI :8000 + Vite :5173)
./start.sh
```

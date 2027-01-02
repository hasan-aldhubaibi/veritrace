# VeriTrace v2.5 — Self-Correcting Agentic RAG & Hallucination-Auditing Workbench

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-bf16%20GradCache%20%2B%20LoRA-EE4C2C?logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-SSE%20Streaming-009688?logo=fastapi&logoColor=white)
![Google GenAI](https://img.shields.io/badge/Google%20GenAI-google--genai%20SDK-4285F4?logo=google&logoColor=white)
![React](https://img.shields.io/badge/React%2018-Gemini%20Matte%20UI-61DAFB?logo=react&logoColor=black)
![ChromaDB](https://img.shields.io/badge/Retrieval-BGE--base%20%2B%20BM25%20%2B%20RRF-6D28D9)

**VeriTrace v2.5** is a production-grade, glass-box **Self-Correcting Agentic RAG & Hallucination-Auditing Workbench** featuring **real PyTorch models fine-tuned on public academic datasets** (`SciFact`, `MS MARCO`, `RAGTruth`, `VitaminC`, `MultiNLI`, `HaluEval`), **post-hoc Temperature Scaling calibration ($T^*$)**, **MC Dropout epistemic uncertainty & selective escalation**, a **borderless Google Gemini Matte 6-tab UI**, and a reproducible **6-Configuration Quantitative Evaluation & Ablation Lab** (150 total benchmark runs).

---

## Architecture: 7-Stage Pipeline with Selective Uncertainty Escalation

```mermaid
flowchart TD
    Q["User Query + Runtime PipelineConfig"] --> CF["Optional Multi-Turn Coreference Rewriter"]
    CF --> S1["Stage 1: Adaptive Query Router & Multi-Hop Decomposer<br/>(Structured JSON via Gemini)"]
    S1 --> S2["Stage 2: Hybrid Retrieval & Reciprocal Rank Fusion<br/>(Base / Fine-Tuned BGE-base Dense + Okapi BM25, RRF k=60)"]
    S2 --> S3["Stage 3: Cross-Encoder Neural Reranker<br/>(BAAI/bge-reranker-base + Sigmoid Calibration, Top-20 → Top-5)"]
    S3 --> S4["Stage 4: Corrective RAG (CRAG) Relevance Grader<br/>(RELEVANT / AMBIGUOUS / IRRELEVANT)"]
    S4 -->|"Sufficiency < 0.60 & Retry < Max"| RW["CRAG Corrective Query Rewriter"]
    RW --> S2
    S4 -->|"Sufficiency >= 0.60 or Post-Retry"| S5["Stage 5: Grounded Cited Generator<br/>(Strict Citations / Abstention / Hybrid Fallback)"]
    S5 --> S6["Stage 6: Calibrated DeBERTa-v3 MC Dropout Auditor<br/>(T=10 Passes, T*=1.1975, Epistemic σ)"]
    S6 -->|"σ < 0.06 & Conf ≥ 0.80"| LOCAL["Accept Locally (0 Gemini API Calls)"]
    S6 -->|"σ ≥ 0.06 or Conf < 0.80"| ESC["Escalate ONLY Uncertain Claims → Gemini Judge"]
    LOCAL --> MERGE["Merged Claim Audit Report"]
    ESC --> MERGE
    MERGE -->|"Hallucination Rate > 0.15 or Unsupported > 0"| S7["Stage 7: Self-Correction Regeneration Pass<br/>(Prune/Fix Unsupported Claims + Re-Audit)"]
    S7 --> OUT["Verified Glass-Box Response + Before/After Diff<br/>(Streamed Live via SSE)"]
    MERGE -->|"0 Unsupported & Rate <= 0.15"| OUT
```

---

## Borderless Google Gemini Matte UI (6-Tab Research Workbench)

Tonal elevation replaces harsh wireframe borders (`#131314` canvas, `#1E1F20` surface, `#282A2C` elevated/input/popover, **100% solid opaque popovers** with `opacity: 1 !important`, `backdrop-filter: none`, `z-index: 60`). Choose across **4 themes** (`Gemini Matte` default, `Warm Charcoal`, `Soft Obsidian`, `Crisp Light`) and **5 accents** (`Google Blue` default, `Soft Indigo`, `Sage Emerald`, `Warm Amber`, `Soft Rose`).

| Tab | Key Capabilities |
| :--- | :--- |
| **1. Workbench** | Live 7-stage SSE trace stepper, `AbortController` Stop button, Grounding Policy switch (`Strict Doc` / `Hybrid Assistant`), `Base vs Fine-Tuned BGE-base`, Auditor Mode (`Selective` default / `Dual` / `Local` / `Gemini`), `API Saved %`, `T*`, per-claim `σ`, KaTeX math rendering, claim-to-quote highlighting, Stage 7 diff, SQLite History drawer & multi-turn coreference rewriting. |
| **2. Live Arena** | Concurrently streams **Plain LLM**, **Naive RAG**, and **VeriTrace + FT** side-by-side with live KPI strips and **Stop All**. |
| **3. Training Studio** | Displays BGE-base GradCache & DeBERTa-v3-base LoRA loss curves, **10-bin Reliability Diagram (Before vs After `T*`)**, **External & Zero-Shot OOD Bar Chart**, **3×3 RAGTruth Confusion Matrix**, and an **Interactive MC Dropout Sandbox** with adjustable `T=1..20` slider and live `Accepted Locally` vs `Escalate → Gemini` badge. |
| **4. Knowledge Graph** | Interactive SVG concept graph with zoom/search, cross-document bridge highlights, source snippets & one-click Workbench queries. |
| **5. Ablation Lab** | Reproducible **6-configuration** benchmark runner with SQLite disk resume cache, live SSE progress, 4 Recharts visualizations, expandable audit table & ZIP report exporter. |
| **6. Retrieval Explorer** | **4-column** side-by-side retrieval lab (**Base Dense** vs **Fine-Tuned BGE-base** vs **BM25** vs **Hybrid RRF + Rerank**) + semantic/fixed chunk viewer. |

---

## Custom PyTorch Model Fine-Tuning, Calibration & OOD Generalization

Trained locally on **RTX 3050 Laptop GPU (4 GB VRAM, Ampere SM 8.6)** using `fp32` master weights + `bfloat16` autocast, gradient checkpointing, and `AdamW(foreach=False)` — zero benchmark test questions overlap training data.

### Model #1 — `BAAI/bge-base-en-v1.5` (109M, GradCache MNRL, `1,236.9s` CUDA)
- **Training Data:** **5,319** hard-negative triplets (`mteb/scifact` train=`919`, `sentence-transformers/msmarco-bm25` hard=`4,500`, VeriTrace corpus 2×=`300`), `val=400`, effective batch `64` (`mini_batch=4`), 3 epochs, best Epoch `2`.
- **Validation InfoNCE Loss:** `1.4702 → 1.0356` (`-0.4311` at best Epoch `2`: `1.0391`).

| Evaluation Split | Model | Recall@1 | Recall@5 | MRR@5 | NDCG@5 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **SciFact Official Test (Zero-Shot OOD, 5,183 docs)** | Base `bge-base-en-v1.5` | 60.7% | 81.0% | 69.1% | 71.5% |
| **SciFact Official Test (Zero-Shot OOD, 5,183 docs)** | **Fine-Tuned VeriTrace BGE-base** | **69.3% (+8.7 pp)** | **87.5% (+6.5 pp)** | **76.4% (+7.3 pp)** | **78.8% (+7.3 pp)** |
| VeriTrace 20-Q Academic Corpus | Base `bge-base-en-v1.5` | 95.0% | 100.0% | 97.5% | 72.5% |
| VeriTrace 20-Q Academic Corpus | Fine-Tuned VeriTrace BGE-base | 90.0% | 97.5% | 93.8% | 68.8% |

> *Honest Domain-Shift Finding:* Scaling external scientific/QA pairs (5,419 external vs. 300 in-domain) delivers large **+6.5 to +8.7 pp** gains on the 5,183-doc SciFact OOD corpus while slightly shifting recall on the small 20-Q VeriTrace corpus.

### Model #2 — `microsoft/deberta-v3-base` (184M, PEFT LoRA `r=16, α=32`, `5,391.3s` CUDA)
- **Training Data:** **13,225** balanced 3-class examples (`wandb/RAGTruth-processed`=`6,400`, `tals/vitaminc`=`5,100`, `nyu-mll/multi_nli`=`3,000`, VeriTrace=`225`), held-out `val=1,500`.
- **Trainable Parameters:** `3,247,107 / 187,671,558` (**1.73%**) merged cleanly via `merge_and_unload()`.
- **Validation Progression:** Ep1 `Acc=62.7% / Macro-F1=61.9% / AUROC=0.8389` → Ep2 `67.0% / 66.1% / 0.8946` → Ep3 **`70.7% / 70.4% / 0.8992`**.
- **Post-Hoc Temperature Scaling:** **`T* = 1.1975`** | **`ECE`: `0.0548 → 0.0389` (-29.0% relative)** | `Brier`: `0.4093 → 0.4054` | `NLL`: `0.7022 → 0.6943`.

| External Evaluation Benchmark | Split / Shift | n | 3-Class / Bin Acc. | Macro-F1 | Binary Halluc. F1 | Binary AUROC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Untuned `DeBERTa-v3-base` Baseline | RAGTruth (Zero-Shot) | 400 | 19.8% | 11.0% | 57.4% | 0.3822 |
| **Tuned & Calibrated `DeBERTa-v3-base`** | **RAGTruth Test (ID)** | **1,200** | **66.2%** | **56.8%** | **64.1%** | **0.8126** |
| Tuned & Calibrated `DeBERTa-v3-base` | SciFact (Zero-Shot OOD) | 400 | 56.0% | 18.8% | 68.8% | 0.5667 |
| Tuned & Calibrated `DeBERTa-v3-base` | HaluEval QA (Zero-Shot OOD) | 1,000 | 39.8% | 21.0% | 56.2% | 0.4204 |

> *OOD Error Analysis:* On `HaluEval QA` (short Wikipedia answers stripped of framing), 441/500 clean answers mapped to `PARTIALLY_SUPPORTED` rather than `SUPPORTED`—demonstrating neutral-framing shift and motivating **MC Dropout Selective Uncertainty Escalation** instead of blindly trusting any standalone local verifier.

![PyTorch Fine-Tuning Curves & RAGTruth Test Matrix](exports/report_bundle/05_training_curves_and_nli_confusion.png)
![Temperature Scaling Calibration & OOD Benchmarks](exports/report_bundle/06_calibration_and_ood_benchmarks.png)
![Base vs. Fine-Tuned BGE-base Retrieval Lift](exports/report_bundle/07_base_vs_finetuned_retrieval.png)

---

## Quantitative Benchmark Results (25 Questions × 6 Configurations = 150 Runs)

Run ID: `run_ae10197290` (configs 1–5 reused cleanly via SQLite cache; Config #6 `veritrace_finetuned` ran live on CUDA with **768-dim Fine-Tuned `BGE-base`** + **Calibrated `DeBERTa-v3-base` MC Dropout Selective Escalation**).

### Table 1: End-to-End Generation, Faithfulness & Efficiency Ablation

| Configuration | Answer Acc. | Faithfulness | Halluc. Rate | Abstention | Token F1 | ROUGE-L | Sem. Sim. | Mean Lat. (s) | P95 Lat. (s) | Mean Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Plain LLM** | 92.5% | 89.2% | 10.1% | 60.0% | 32.5% | 26.3% | 85.6% | 5.00s | 10.51s | 299 |
| **Naive RAG** | 90.0% | 99.5% | 0.0% | 100.0% | 47.9% | 44.4% | 87.3% | 4.42s | 5.04s | 1,895 |
| **Hybrid + Rerank** | **100.0%** | **100.0%** | **0.0%** | **100.0%** | 50.3% | 44.9% | 89.3% | **2.42s** | **4.86s** | 2,493 |
| **CRAG + Audit** | **100.0%** | **100.0%** | **0.0%** | **100.0%** | **50.9%** | **45.9%** | **89.8%** | 28.96s | 71.19s | 10,877 |
| **VeriTrace Full** | 97.5% | **100.0%** | **0.0%** | **100.0%** | 49.9% | 45.7% | 88.8% | 25.12s | 78.35s | 10,656 |
| **VeriTrace + FT (v2.5)** | 97.5% | **100.0%** | **0.0%** | **100.0%** | 45.0% | 39.9% | 88.7% | **19.54s (-22.2%)** | **52.91s (-32.5%)** | 11,255 |

### Table 2: Retrieval Quality & Selective Escalation Telemetry

| Configuration | Recall@5 | Precision@5 | MRR | NDCG@5 | CRAG Rewrites | API Saved % | Mean σ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Naive RAG** | 94.6% | 47.0% | 92.5% | 73.8% | 0 | — | — |
| **Hybrid + Rerank** | 100.0% | 34.0% | 100.0% | 90.6% | 0 | — | — |
| **CRAG + Audit** | 100.0% | 34.0% | 100.0% | 90.8% | 21 | — | — |
| **VeriTrace Full** | 98.8% | 32.0% | 100.0% | 90.9% | 21 | — | — |
| **VeriTrace + FT (v2.5)** | 98.8% | 32.0% | 100.0% | **91.3%** | 23 | **20.0%** | **0.0593** |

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

# 3. Train both custom PyTorch models locally (GradCache + LoRA, bf16, T* Calibration, 3 OOD Sets)
#    Note: Model weights in storage/models/ are git-ignored; reproduce anytime with:
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True backend/.venv/bin/python scripts/train_models.py

# 4. Run all automated backend tests
PYTHONPATH=backend backend/.venv/bin/pytest -v backend/tests

# 5. Run the 6-configuration quantitative benchmark & export all 7 PNG charts + CSV/MD/LaTeX
backend/.venv/bin/python scripts/run_benchmark.py --questions 25 --configs all --export-dir exports/report_bundle

# 6. Regenerate the print-ready A4 university report PDF
backend/.venv/bin/python scripts/generate_university_report.py

# 7. Launch the interactive 6-tab Gemini Matte workbench (FastAPI :8000 + Vite :5173)
./start.sh
```

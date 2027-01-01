# VeriTrace — Self-Correcting Agentic RAG & Hallucination-Auditing Workbench

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-SSE%20Streaming-009688?logo=fastapi&logoColor=white)
![Google GenAI](https://img.shields.io/badge/Google%20GenAI-google--genai%20SDK-4285F4?logo=google&logoColor=white)
![React](https://img.shields.io/badge/React%2018-TypeScript%20%2B%20Tailwind-61DAFB?logo=react&logoColor=black)
![ChromaDB](https://img.shields.io/badge/Retrieval-BGE--base%20768d%20%2B%20BM25%20%2B%20RRF-6D28D9)

**VeriTrace** is a production-grade, glass-box **Self-Correcting Agentic RAG & Hallucination-Auditing Workbench** paired with a reproducible **5-Configuration Quantitative Evaluation & Ablation Lab**.

Rather than treating Retrieval-Augmented Generation as a black-box chatbot, VeriTrace streams every internal decision in real time via Server-Sent Events (SSE), exposes exact Dense, BM25, RRF, and Cross-Encoder scores for every retrieved chunk, decomposes answers into **FActScore-style atomic claims** linked to verbatim source quotes, automatically triggers **Stage 7 self-correction** whenever hallucinations exceed threshold, and exports publication-ready CSV, Markdown, LaTeX, and 300-DPI white-background Matplotlib charts.

---

## Architecture: 7-Stage Self-Correcting Agentic RAG Pipeline

```mermaid
flowchart TD
    Q["User Query + Runtime PipelineConfig"] --> S1["Stage 1: Adaptive Query Router & Multi-Hop Decomposer<br/>(Structured JSON via Gemini)"]
    S1 --> S2["Stage 2: Hybrid Retrieval & Reciprocal Rank Fusion<br/>(BGE-base-en-v1.5 Dense + Okapi BM25, RRF k=60)"]
    S2 --> S3["Stage 3: Cross-Encoder Neural Reranker<br/>(BAAI/bge-reranker-base + Sigmoid Calibration, Top-20 to Top-5)"]
    S3 --> S4["Stage 4: Corrective RAG (CRAG) Relevance Grader<br/>(RELEVANT / AMBIGUOUS / IRRELEVANT)"]
    S4 -->|"Sufficiency < 0.60 & Retry < Max"| RW["CRAG Corrective Query Rewriter"]
    RW --> S2
    S4 -->|"Sufficiency >= 0.60 or Post-Retry"| S5["Stage 5: Grounded Cited Answer Generator<br/>(Strict Citations [1]..[5] or Calibrated Abstention)"]
    S5 --> S6["Stage 6: Atomic Claim Decomposition & Hallucination Auditor<br/>(SUPPORTED / PARTIAL / UNSUPPORTED + Verbatim Quotes)"]
    S6 -->|"Hallucination Rate > 0.15 or Unsupported > 0"| S7["Stage 7: Self-Correction Regeneration Pass<br/>(Prune/Fix Unsupported Claims + Re-Audit)"]
    S7 --> OUT["Verified Glass-Box Response + Before/After Diff<br/>(Streamed Live via SSE)"]
    S6 -->|"Hallucination Rate <= 0.15 & 0 Unsupported"| OUT
```

---

## LLM Course Concepts Implemented

| Course Topic | VeriTrace Implementation | Source File |
| :--- | :--- | :--- |
| **Structure-Aware vs. Fixed Chunking** | Dual ingestion pipeline: heading/sentence-aware semantic chunks (~400 words, 60-word overlap, `[Document \| Section]` context header) vs. naive 1,000-char fixed windows | [chunker.py](backend/app/services/chunker.py) |
| **Dense Bi-Encoder Embeddings** | Local `BAAI/bge-base-en-v1.5` (768-dim, L2-normalized) with BGE asymmetric passage-search query prefix (`Represent this sentence for searching relevant passages: `) in ChromaDB cosine space | [document_store.py](backend/app/services/document_store.py) |
| **Sparse Lexical Retrieval (Okapi BM25)** | Persisted `BM25Okapi` index with domain-aware technical tokenizer preserving acronyms (`NF4`, `GQA`), hyphens (`self-attention`), and numeric assignments (`k1=1.5`) | [chunker.py](backend/app/services/chunker.py), [retriever.py](backend/app/services/retriever.py) |
| **Reciprocal Rank Fusion (RRF)** | Exact scale-invariant fusion $\text{RRF}(d) = \sum_{r \in \{\text{dense}, \text{bm25}\}} \frac{1}{60 + \text{rank}_r(d)}$ | [retriever.py](backend/app/services/retriever.py) |
| **Cross-Encoder Neural Reranking** | Local `BAAI/bge-reranker-base` with numerically stable sigmoid calibration $\sigma(z) = \frac{1}{1 + e^{-z}}$ mapping top-20 fused hits to top-5 | [retriever.py](backend/app/services/retriever.py) |
| **Adaptive Routing & Multi-Hop Decomposition** | Structured JSON router classifying `SIMPLE_FACT`, `MULTI_HOP_REASONING`, `COMPARISON`, `OUT_OF_SCOPE` and generating 1–3 focused sub-queries | [query_planner.py](backend/app/services/query_planner.py) |
| **Corrective RAG (CRAG)** | Structured relevance grading (`RELEVANT`, `AMBIGUOUS`, `IRRELEVANT`), sufficiency scoring, automatic query rewriting below `0.60`, and abstention flagging on unanswerable traps | [crag_grader.py](backend/app/services/crag_grader.py) |
| **Constrained Structured Outputs** | Modern `google-genai` SDK using `response_mime_type="application/json"` with Pydantic v2 `response_schema`, async semaphore concurrency, and exponential backoff with jitter | [llm_client.py](backend/app/services/llm_client.py) |
| **FActScore Atomic Claim Auditing & Self-Correction** | Decomposes draft answers into verifiable atomic claims with exact verbatim chunk quotes, computes faithfulness/hallucination rates, and triggers Stage 7 regeneration + re-audit | [claim_auditor.py](backend/app/services/claim_auditor.py) |
| **Quantitative Evaluation & LLM-as-a-Judge** | 5-configuration ablation lab over 25 verified questions with deterministic IR/NLG metrics, uniform external rubric judging, SQLite disk caching, and 300-DPI print-ready export | [metrics.py](backend/app/evaluation/metrics.py), [judge.py](backend/app/evaluation/judge.py), [runner.py](backend/app/evaluation/runner.py) |

---

## Quantitative Evaluation Metrics & Formulas

VeriTrace evaluates **5 ablated configurations** (`plain_llm`, `naive_rag`, `hybrid_rerank_rag`, `crag_rag`, `veritrace_full`) on a curated **25-question benchmark** (`8 single_hop`, `6 numerical_exact`, `6 multi_hop`, `5 unanswerable_trap`) grounded in 5 technical academic documents (`data/corpus/`):

### 1. Deterministic Retrieval Metrics (Top-5)
- **Recall@5**: Fraction of required gold evidence phrases surfaced within the top-5 chunks from expected documents.
- **Precision@5**: Fraction of top-5 retrieved chunks containing required evidence.
- **MRR (Mean Reciprocal Rank)**:
  $$\text{MRR} = \frac{1}{|Q|} \sum_{i=1}^{|Q|} \frac{1}{\text{rank}_i}$$
- **NDCG@5 (Normalized Discounted Cumulative Gain)**:
  $$\text{DCG@5} = \sum_{i=1}^{5} \frac{2^{\text{rel}_i} - 1}{\log_2(i + 1)}, \qquad \text{NDCG@5} = \frac{\text{DCG@5}}{\text{IDCG@5}}$$

### 2. Generation Accuracy, Faithfulness & Efficiency
- **Token F1**: SQuAD-style normalized unigram precision/recall harmonic mean.
- **ROUGE-L F1**: Longest Common Subsequence overlap against the gold reference answer.
- **Semantic Similarity**: Symmetric cosine similarity between `BAAI/bge-base-en-v1.5` embeddings of generated and reference answers.
- **LLM-Judge Answer Accuracy**: Structured rubric (`0.0`, `0.5`, `1.0`) applied uniformly across all 5 configs.
- **Faithfulness & Hallucination Rate**:
  $$\text{Faithfulness} = \frac{N_{\text{supported}} + 0.5 \cdot N_{\text{partial}}}{N_{\text{total}}}, \qquad \text{Hallucination Rate} = \frac{N_{\text{unsupported}}}{N_{\text{total}}}$$
- **Unanswerable Abstention Accuracy**: Fraction of the 5 unanswerable trap questions where the system faithfully abstained without fabricating facts.
- **Self-Correction Recovery Rate**:
  $$\text{Recovery Rate} = \frac{U_{\text{initial}} - U_{\text{final}}}{U_{\text{initial}}}$$
- **Efficiency**: Mean Latency (s), P95 Latency (s), and Mean Total Tokens / Query tracked directly from Gemini `usage_metadata`.

---

## Quantitative Benchmark Results (25 Questions × 5 Configurations)

Real, end-to-end ablation metrics computed on the curated 5-document LLM academic corpus (`data/corpus/`) and 25-question benchmark (`data/benchmark/eval_dataset.json`, Run ID: `run_d5cc2209c7`) using local `BAAI/bge-base-en-v1.5` (768-dim) embeddings and `BAAI/bge-reranker-base` on CUDA.

> **Benchmark Transparency Note:** Runs 1–118 executed on `gemini-3.5-flash-lite` (Free Tier: 500 req/day, 15 RPM); after reaching the 500 RPD quota cap, the final 7 runs (`veritrace_full` `Q19`–`Q25`) completed seamlessly via SQLite cache resume on `gemini-3.1-flash-lite`. Wall-clock latency on multi-stage configs (`CRAG + Audit`, `VeriTrace Full`) includes Free Tier `15 RPM` retry-backoff waits (`~47–58s` per burst).

### Table 1: End-to-End Generation, Faithfulness & Efficiency Ablation

| Configuration | Answer Accuracy | Faithfulness | Hallucination Rate | Abstention Acc. | Token F1 | ROUGE-L | Semantic Sim. | Mean Latency (s) | Mean Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Plain LLM** | 92.5% | 89.2% | 10.1% | 60.0% | 32.5% | 26.3% | 85.6% | 5.00s | 299 |
| **Naive RAG** | 90.0% | 99.5% | 0.0% | 100.0% | 47.9% | 44.4% | 87.3% | 4.42s | 1895 |
| **Hybrid + Rerank** | 100.0% | 100.0% | 0.0% | 100.0% | 50.3% | 44.9% | 89.3% | 2.42s | 2493 |
| **CRAG + Audit** | 100.0% | 100.0% | 0.0% | 100.0% | 50.9% | 45.9% | 89.8% | 28.96s | 10877 |
| **VeriTrace Full** | 97.5% | 100.0% | 0.0% | 100.0% | 49.9% | 45.7% | 88.8% | 25.12s | 10656 |

### Table 2: Retrieval Quality Ablation (Top-5 Chunks)

| Configuration | Recall@5 | Precision@5 | MRR | NDCG@5 | CRAG Rewrites | Self-Correction Triggers |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Naive RAG** | 94.6% | 47.0% | 92.5% | 73.8% | 0 | 0 |
| **Hybrid + Rerank** | 100.0% | 34.0% | 100.0% | 90.6% | 0 | 0 |
| **CRAG + Audit** | 100.0% | 34.0% | 100.0% | 90.8% | 21 | 0 |
| **VeriTrace Full** | 98.8% | 32.0% | 100.0% | 90.9% | 21 | 0 |

### Table 3: Per-Category Accuracy Breakdown

| Configuration | Single-Hop | Numerical Exact | Multi-Hop | Unanswerable Trap |
| :--- | :---: | :---: | :---: | :---: |
| **Plain LLM** | 100.0% | 75.0% | 100.0% | 60.0% |
| **Naive RAG** | 93.8% | 100.0% | 75.0% | 100.0% |
| **Hybrid + Rerank** | 100.0% | 100.0% | 100.0% | 100.0% |
| **CRAG + Audit** | 100.0% | 100.0% | 100.0% | 100.0% |
| **VeriTrace Full** | 100.0% | 100.0% | 91.7% | 100.0% |

### Key Measured Lifts
- **Hallucination Elimination:** Drops from **10.1%** (`Plain LLM`) down to **0.0%** across all hybrid/verified RAG pipelines, lifting Faithfulness from **89.2%** → **100.0%** (+10.8 pp).
- **Calibrated Abstention on Unanswerable Traps:** Rises from **60.0%** (`Plain LLM`, failing 2/5 traps) to **100.0%** (+40.0 pp) across all RAG configurations.
- **Accuracy Lift:** `Hybrid + Rerank` and `CRAG + Audit` hit **100.0%** (+7.5 pp vs. `Plain LLM`, +10.0 pp vs. `Naive RAG`); `VeriTrace Full` scores **97.5%** (+5.0 pp vs. `Plain LLM`, +7.5 pp vs. `Naive RAG`).
- **Retrieval Ranking Gains:** Upgrading fixed-size dense retrieval (`NDCG@5 = 73.8%`, `MRR = 92.5%`, `Recall@5 = 94.6%`) to semantic chunking + Hybrid BM25/RRF + `bge-reranker-base` boosts **NDCG@5 to 90.9%** (+17.1 pp), **MRR to 100.0%** (+7.5 pp), and **Recall@5 up to 100.0%** (+5.4 pp).
- **Pareto Champion:** `Hybrid + Rerank` achieves **100.0% Accuracy / 100.0% Faithfulness / 0.0% Hallucination** in **2.42s** mean latency with zero rate-limit overhead; `CRAG + Audit` and `VeriTrace Full` add full claim-level traceability and verbatim quote auditing.

### Publication-Ready 300-DPI Charts

![Ablation Accuracy, Faithfulness & Semantic Similarity](exports/report_bundle/01_ablation_accuracy_faithfulness.png)
![Hallucination Reduction vs. Calibrated Abstention](exports/report_bundle/02_hallucination_and_abstention.png)
![Retrieval Quality Ablation: Recall@5, MRR & NDCG@5](exports/report_bundle/03_retrieval_ablation.png)
![Quality vs. Latency Trade-Off & Pareto Frontier](exports/report_bundle/04_accuracy_vs_latency_tradeoff.png)

---

## Setup & Installation (Ubuntu Linux / 4GB VRAM Friendly)

### Prerequisites
- Python **3.10+** (verified on Python 3.14.4 / Ubuntu 26.04)
- Node.js **20+** & npm
- A Google AI Studio **Gemini API Key** (`GEMINI_API_KEY`)

### 1. Configure Environment Variables
```bash
cd veritrace
cp .env.example .env
```
Open `.env` and replace `your_gemini_api_key_here` with your real Gemini API key:
```dotenv
GEMINI_API_KEY=your_real_gemini_api_key
GEMINI_FAST_MODEL=gemini-3.5-flash-lite
GEMINI_STRONG_MODEL=gemini-3.5-flash-lite
```

### 2. Install Backend & Frontend Dependencies
```bash
# Backend virtual environment
python3 -m venv backend/.venv
backend/.venv/bin/pip install -r backend/requirements.txt

# Frontend dependencies
cd frontend && npm install && cd ..
```

### 3. Launch the Full Workbench (One Command)
```bash
./start.sh
```
- **Web Workbench:** `http://localhost:5173`
- **FastAPI Docs:** `http://localhost:8000/docs`

### 4. Run Automated Unit & Smoke Tests
```bash
PYTHONPATH=backend backend/.venv/bin/pytest -v backend/tests
```

---

## Reproducing the 25-Question Ablation Benchmark & Report Charts

Run the full 5-configuration ablation study via the Web UI (**Evaluation & Ablation Lab** tab) or directly from the CLI:

```bash
# Full 25-question x 5-config benchmark with SQLite disk cache & 300-DPI chart export
backend/.venv/bin/python scripts/run_benchmark.py --questions 25 --configs all --export-dir exports/report_bundle

# Quick 10-question stratified demo run
backend/.venv/bin/python scripts/run_benchmark.py --questions 10 --configs all
```

### Exported Print-Ready Report Assets (`exports/report_bundle/`)
Every benchmark run (or clicking **Export Print-Ready Report Bundle (.zip)** in the UI) writes:
- `exports/report_bundle/ablation_summary.csv` — Aggregated metrics across all 5 configs
- `exports/report_bundle/per_question_results.csv` — Per-question answers, scores, latency, and tokens
- `exports/report_bundle/report_tables.md` — Copy-paste Markdown benchmark tables
- `exports/report_bundle/report_tables.tex` — Publication-ready `booktabs` LaTeX tables
- `exports/report_bundle/01_ablation_accuracy_faithfulness.png` — Grouped bar chart (300 DPI, pure `#FFFFFF` background)
- `exports/report_bundle/02_hallucination_and_abstention.png` — Hallucination drop vs. calibrated abstention chart
- `exports/report_bundle/03_retrieval_ablation.png` — Recall@5, MRR, and NDCG@5 retrieval ablation chart
- `exports/report_bundle/04_accuracy_vs_latency_tradeoff.png` — Quality vs. latency scatter plot with Pareto frontier

> **Hardware Note:** Local embeddings (`BAAI/bge-base-en-v1.5`, 768-dim) and neural reranking (`BAAI/bge-reranker-base`) automatically detect free GPU VRAM (`DEVICE_PREFERENCE=auto`), execute under `torch.inference_mode()` with bounded batch sizes (`16`/`8`), and fall back cleanly to CPU on CUDA OOM—verified running simultaneously on an NVIDIA RTX 3050 (4GB VRAM) with ~2.0 GiB free VRAM remaining.

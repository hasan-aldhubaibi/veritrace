# VeriTrace Quantitative Ablation Benchmark Report

- **Run ID:** `run_ae10197290`
- **Generated:** `2027-01-02T10:52:11.984696+00:00`
- **Benchmark Size:** 25 questions
- **Models:** Fast = `gemini-3.1-flash-lite`, Judge = `gemini-3.1-flash-lite`

## Table 1: End-to-End Generation, Faithfulness & Efficiency Ablation

| Configuration | Answer Accuracy | Faithfulness | Hallucination Rate | Abstention Acc. | Token F1 | ROUGE-L | Semantic Sim. | Mean Latency (s) | Mean Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Plain LLM** | 92.5% | 89.2% | 10.1% | 60.0% | 32.5% | 26.3% | 85.6% | 5.00s | 299 |
| **Naive RAG** | 90.0% | 99.5% | 0.0% | 100.0% | 47.9% | 44.4% | 87.3% | 4.42s | 1895 |
| **Hybrid + Rerank** | 100.0% | 100.0% | 0.0% | 100.0% | 50.3% | 44.9% | 89.3% | 2.42s | 2493 |
| **CRAG + Audit** | 100.0% | 100.0% | 0.0% | 100.0% | 50.9% | 45.9% | 89.8% | 28.96s | 10877 |
| **VeriTrace Full** | 97.5% | 100.0% | 0.0% | 100.0% | 49.9% | 45.7% | 88.8% | 25.12s | 10656 |
| **VeriTrace + FT** | 97.5% | 100.0% | 0.0% | 100.0% | 45.0% | 39.9% | 88.7% | 19.54s | 11255 |

## Table 2: Retrieval Quality Ablation (Top-5 Chunks)

| Configuration | Recall@5 | Precision@5 | MRR | NDCG@5 | CRAG Rewrites | Self-Correction Triggers |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Naive RAG** | 94.6% | 47.0% | 92.5% | 73.8% | 0 | 0 |
| **Hybrid + Rerank** | 100.0% | 34.0% | 100.0% | 90.6% | 0 | 0 |
| **CRAG + Audit** | 100.0% | 34.0% | 100.0% | 90.8% | 21 | 0 |
| **VeriTrace Full** | 98.8% | 32.0% | 100.0% | 90.9% | 21 | 0 |
| **VeriTrace + FT** | 98.8% | 32.0% | 100.0% | 91.3% | 23 | 0 |

## Table 3: Per-Category Accuracy Breakdown

| Configuration | Single-Hop | Numerical Exact | Multi-Hop | Unanswerable Trap |
| :--- | :---: | :---: | :---: | :---: |
| **Plain LLM** | 100.0% | 75.0% | 100.0% | 60.0% |
| **Naive RAG** | 93.8% | 100.0% | 75.0% | 100.0% |
| **Hybrid + Rerank** | 100.0% | 100.0% | 100.0% | 100.0% |
| **CRAG + Audit** | 100.0% | 100.0% | 100.0% | 100.0% |
| **VeriTrace Full** | 100.0% | 100.0% | 91.7% | 100.0% |
| **VeriTrace + FT** | 100.0% | 100.0% | 91.7% | 100.0% |

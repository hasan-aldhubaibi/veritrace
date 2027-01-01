# LLM Hallucinations, Claim Auditing, and Quantitative Evaluation

## 1. Taxonomy of LLM Hallucinations

In Retrieval-Augmented Generation and open-domain NLP, a **hallucination** occurs when a model generates fluent, confident text that is unfaithful to the provided source context or factually false. Rigorous auditing distinguishes two primary categories (Ji et al., 2023; Huang et al., 2023):

1. **Intrinsic Hallucination**: The generated output **directly contradicts** facts explicitly stated in the retrieved source passages. Examples include inverting a numerical comparison (claiming MHA uses less memory than GQA), misquoting a parameter constant (writing `k1=3.5` when the source states `k1=1.5`), or attributing a property of Document A to an entity in Document B.
2. **Extrinsic Hallucination**: The generated output **cannot be verified** from the provided source context—either because it fabricates non-existent dates, benchmarks, or citations, or because it injects ungrounded external parametric memory when the prompt strictly requires grounded evidence.

In high-stakes enterprise and academic RAG settings, **faithfulness** (strict adherence to retrieved evidence) is distinct from general world-knowledge correctness. When the corpus does not contain the answer to a user's question, the only faithful behavior is explicit **calibrated abstention** (refusing to fabricate an answer).

## 2. FactScore, Atomic Claim Decomposition, and Self-Correction

Evaluating a multi-sentence RAG response with a single coarse pass/fail label hides partial hallucinations—an answer with 5 true sentences and 1 fabricated citation looks plausible at a glance. **FActScore** (Fine-grained Atomic Evaluation of Factual Precision, Min et al., 2023) resolves this by decomposing every generated response into a list of minimal, self-contained **atomic claims** (single verifiable propositions) and judging each claim independently against retrieved evidence passages using Natural Language Inference (NLI) or a structured LLM verifier.

Under three-way atomic verification (`SUPPORTED`, `PARTIALLY_SUPPORTED`, `UNSUPPORTED`), quantitative grounding metrics are defined as:

$$\text{Faithfulness} = \frac{N_{\text{supported}} + 0.5 \cdot N_{\text{partial}}}{N_{\text{total}}}, \qquad \text{Hallucination Rate} = \frac{N_{\text{unsupported}}}{N_{\text{total}}}$$

When a system properly abstains on an unanswerable question without fabricating claims, its hallucination rate is $0.0$ and its faithfulness score is $1.0$.

### Closed-Loop Self-Correction
Instead of merely logging hallucination scores passively, **self-correcting agentic RAG** pipelines convert the atomic audit report into actionable structured feedback. Whenever the initial draft's hallucination rate exceeds a tolerance threshold (for example, **$> 0.15$**, or any `UNSUPPORTED` claim is detected), a regeneration pass instructs the model to preserve all `SUPPORTED` statements and citations while removing or correcting every `UNSUPPORTED` claim against the verbatim retrieved evidence. Re-auditing the revised answer measures the **Self-Correction Recovery Rate**:

$$\text{Recovery Rate} = \frac{U_{\text{initial}} - U_{\text{final}}}{U_{\text{initial}}}$$

where $U_{\text{initial}}$ is the count of initially unsupported claims across triggered runs and $U_{\text{final}}$ is the count remaining after regeneration. Combining Corrective RAG (Document 02) before generation with FactScore-style atomic self-correction after generation mitigates both retrieval-induced and generation-induced hallucinations.

## 3. The RAGAS Evaluation Framework

**RAGAS** (Retrieval-Augmented Generation Assessment, Es et al., 2023) established a widely adopted four-metric suite separating retrieval quality from generator grounding:

| RAGAS Metric | Evaluates | Core Computation Principle |
| :--- | :--- | :--- |
| **Faithfulness** | Generator vs. Context | Fraction of decomposed claims logically entailed by retrieved passages |
| **Answer Relevance** | Generator vs. Query | Mean cosine similarity between original query and $N$ synthetic questions reverse-generated from the answer |
| **Context Precision** | Retriever Ranking | Signal-to-noise weighted average precision rewarding relevant chunks placed at higher ranks (top-1 > top-5) |
| **Context Recall** | Retriever Coverage | Fraction of sentences in the gold-standard reference answer attributable to the retrieved chunks |

Crucially, isolating retrieval metrics from generation metrics prevents misdiagnosis: if Context Recall is low, upgrading the generator model will not fix missing facts; conversely, if Context Recall is high but Faithfulness is low, the bottleneck lies in grounding prompts, lost-in-the-middle effects, or missing post-generation verification.

## 4. Deterministic Information Retrieval and NLG Metrics

Reproducible academic benchmarks pair LLM-based faithfulness audits with deterministic, zero-variance mathematical metrics:

### 4.1 Retrieval Metrics
- **Recall@K**: Fraction of required gold-standard evidence items retrieved within the top-$K$ passages. Measures whether the retriever found all necessary facts (essential for multi-hop questions spanning 2+ documents).
- **Precision@K**: Fraction of the top-$K$ retrieved passages that are actually relevant. Low Precision@5 injects distractors that trigger lost-in-the-middle degradation.
- **Mean Reciprocal Rank (MRR)**: Evaluates how high the **first** relevant passage appears across query set $Q$:
  $$\text{MRR} = \frac{1}{|Q|} \sum_{i=1}^{|Q|} \frac{1}{\text{rank}_i}$$
  An MRR of $1.0$ means the first relevant chunk is always ranked #1; rank #2 scores $0.50$, rank #5 scores $0.20$.
- **NDCG@K (Normalized Discounted Cumulative Gain)**: Evaluates full graded ranking quality using logarithmic position discounting:
  $$\text{DCG@K} = \sum_{i=1}^{K} \frac{2^{\text{rel}_i} - 1}{\log_2(i + 1)}, \qquad \text{NDCG@K} = \frac{\text{DCG@K}}{\text{IDCG@K}}$$
  where $\text{IDCG@K}$ is the ideal DCG obtained by sorting the relevance scores in descending order.

### 4.2 Lexical and Distributional Generation Metrics
- **SQuAD Token F1**: Normalizes generated and reference answers (lowercasing, stripping punctuation and English articles `a`/`an`/`the`), computes unigram overlap precision $P$ and recall $R$, and returns $\frac{2PR}{P + R}$.
- **ROUGE-L F1** (Lin, 2004): Computes F1 based on the **Longest Common Subsequence (LCS)** between candidate and reference text. Unlike fixed n-gram metrics, ROUGE-L captures sentence-level word order naturally without requiring contiguous matches.
- **BLEU** (Papineni et al., 2002): Geometric mean of clipped 1-to-4-gram precisions multiplied by a brevity penalty; effective for machine translation but poorly correlated with factual accuracy in abstractive QA because valid paraphrases suffer heavy n-gram penalties.
- **Perplexity (PPL)**: Defined as $\text{PPL}(X) = \exp\left(-\frac{1}{T}\sum_{t=1}^{T}\log P_\theta(x_t \mid x_{<t})\right)$. Perplexity measures next-token predictive fluency and uncertainty—it does **not** measure factual truthfulness, as a model can assign very low perplexity to a confident, fluent hallucination.
- **Embedding Semantic Similarity**: Cosine similarity between dense embeddings of the generated answer and the ground-truth answer, capturing paraphrase equivalence missed by lexical overlap.

## 5. LLM-as-a-Judge and Systematic Grading Biases

When evaluating open-ended synthesis and multi-hop reasoning, **LLM-as-a-Judge** (Zheng et al., 2023, MT-Bench) achieves **over 80% agreement with human experts**—matching inter-human annotator agreement—at a fraction of manual cost. However, benchmark designers must explicitly mitigate four empirically documented failure modes:

1. **Position Bias**: In pairwise A-vs-B evaluations, LLM judges systematically favor whichever response appears first (or second, depending on model family). Mitigation: evaluate every pair in both `(A, B)` and `(B, A)` orders and declare a tie on disagreement, or use absolute single-answer scoring against a fixed rubric.
2. **Verbosity Bias**: Judges tend to award higher scores to longer, elaborately formatted answers even when shorter answers are equally accurate or more concise. Mitigation: explicitly instruct the rubric to penalize unsupported filler and evaluate semantic equivalence against a concise reference answer.
3. **Self-Enhancement Bias**: Models rate their own generations **5% to 15% higher** than equivalent answers produced by competing model families. Mitigation: use a stronger judge model, blinded rubric scoring, and cross-validate with deterministic metrics (Token F1, ROUGE-L, Cosine Similarity, Recall@5, MRR).
4. **Weak Unassisted Math/Fact Checking**: Judges without references can miss subtle numerical errors. Mitigation: supply the exact gold-standard ground-truth answer and require structured JSON output (`response_schema`) separating discrete accuracy grades (`0.0`, `0.5`, `1.0`), explicit abstention detection, and claim-level faithfulness counts.

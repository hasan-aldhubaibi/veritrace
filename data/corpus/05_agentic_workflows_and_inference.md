# Agentic LLM Workflows, Structured Decoding, and High-Throughput Inference

## 1. Agentic Reasoning Patterns: CoT, ReAct, and Multi-Stage Routing

Transitioning Large Language Models from passive text predictors into reliable software systems requires structured control loops that interleave reasoning, external retrieval/tool execution, and verification.

### 1.1 ReAct (Reasoning and Acting)
Introduced by Yao et al. (2022), **ReAct** prompts an LLM to alternate between verbal reasoning traces (`Thought`), tool invocations (`Action`), and grounded environment feedback (`Observation`). While pure Chain-of-Thought (CoT) prompting improves multi-step arithmetic, CoT remains vulnerable to hallucinating intermediate facts on knowledge-intensive benchmarks such as HotpotQA and FEVER. By grounding intermediate thoughts in external lookup observations, ReAct dramatically reduces factual error propagation compared to both CoT-only and Act-only baselines.

### 1.2 Adaptive Routing and Structured Control Loops
Production agentic architectures replace unbounded open-ended agent loops (which suffer from runaway latency and token costs) with bounded, deterministic state machines:
- **Adaptive Query Router**: Classifies incoming queries into distinct execution paths (`SIMPLE_FACT`, `MULTI_HOP_REASONING`, `COMPARISON`, or `OUT_OF_SCOPE`) so simple lookups avoid unnecessary multi-query overhead while multi-hop queries decompose into 2–3 targeted sub-queries.
- **Verification & Self-Correction Gates**: Bounded retry loops (e.g., `max_crag_retries = 1` for retrieval correction and a single targeted post-audit regeneration pass) provide measurable accuracy and faithfulness lifts while bounding worst-case latency and API cost.

## 2. Tool Calling and Constrained Structured JSON Decoding

Reliable agentic pipelines depend on machine-parseable contracts between stages (routers, relevance graders, claim verifiers, and LLM judges). Prompting an LLM to "please reply in valid JSON" fails intermittently due to stray prose, missing keys, invalid enum labels, or unescaped quotes.

Modern inference engines guarantee **100% syntactic schema compliance** via **Constrained Decoding** (implemented via Finite-State Machines such as Outlines, or Context-Free Grammar engines such as llama.cpp GBNF and Gemini's `response_mime_type="application/json"` with `response_schema`). At each decoding step $t$:
1. The grammar/FSM state tracks which character prefixes remain valid given the target JSON Schema or Pydantic model.
2. A **token mask** sets the raw logits of all invalid vocabulary tokens to $-\infty$ before softmax sampling.
3. Sampling proceeds exclusively over schema-legal next tokens.

Because the FSM index over the vocabulary can be precompiled and cached per schema, constrained decoding imposes minimal runtime overhead (often under 1–2% latency overhead, and in some JSON-heavy payloads even accelerates generation by deterministically fast-forwarding forced structural tokens like `{"verdict": "`).

## 3. High-Throughput Serving: vLLM and PagedAttention

As analyzed in Document 01, autoregressive decoding stores per-token Key and Value tensors across every layer in GPU VRAM. Earlier LLM serving frameworks (such as FasterTransformer and Hugging Face TGI v0) pre-allocated a single **contiguous** GPU memory slab sized to each request's maximum possible sequence length (`max_seq_len`). Because actual output lengths are unknown beforehand, contiguous allocation suffered from three severe memory pathologies:
- **Internal fragmentation**: Reserved slots for maximum length that are never generated.
- **External fragmentation**: Unusable gaps left between differently sized contiguous allocations.
- **Redundant duplication**: Storing identical prompt KV caches separately across parallel beam-search or multi-sample candidates.

Empirical profiling by Kwon et al. (2023) demonstrated that contiguous KV-cache engines wasted **60% to 80%** of allocated KV-cache GPU memory, severely limiting batch sizes and GPU utilization.

**vLLM** solves this with **PagedAttention**, directly adapting operating-system virtual memory paging to attention tensors:
- Each sequence's logical KV cache is partitioned into fixed-size **KV blocks** (default block size: **$16$ tokens per block**).
- Physical KV blocks are allocated dynamically on demand and can reside **non-contiguously** anywhere in GPU HBM, indexed by a lightweight logical-to-physical **block table**.
- Memory waste occurs only in the final partially filled block of a sequence, reducing KV-cache waste from 60–80% down to **under 4%**.
- Multiple sequences sharing a common system prompt, few-shot prefix, or beam-search history point to the exact same physical KV blocks using **copy-on-write** semantics.

Paired with **continuous (iteration-level) batching**—which inserts newly arriving requests and evicts finished requests at every single decoding step rather than waiting for an entire static batch to complete—vLLM delivers **2x to 4x higher serving throughput** than static-batching systems without altering model outputs.

## 4. Lossless Acceleration: Speculative Decoding

Autoregressive token generation is fundamentally **memory-bandwidth bound**: generating a single token requires streaming all model weights from HBM into compute registers to execute a low-arithmetic-intensity matrix-vector product. Consequently, verifying 5 candidate tokens in parallel takes almost the same wall-clock time as generating 1 token.

**Speculative Decoding** (Leviathan et al., 2023; Chen et al., 2023) exploits this hardware asymmetry by pairing two models:
1. A compact, fast **draft model** $M_q$ (e.g., 1B–7B parameters) autoregressively proposes a draft sequence of $\gamma$ candidate tokens (typically **$\gamma = 4$ to $8$** tokens).
2. The large **target model** $M_p$ (e.g., 70B parameters) evaluates all $\gamma + 1$ positions in a **single parallel forward pass**.
3. Each drafted token $x_i$ is accepted via **modified rejection sampling**:
   - If $p(x_i) \ge q(x_i)$, accept $x_i$ unconditionally.
   - If $p(x_i) < q(x_i)$, accept with probability $\frac{p(x_i)}{q(x_i)}$; if rejected, discard remaining drafted tokens and sample a corrected token from the residual distribution $\text{norm}(\max(0, p(x) - q(x)))$.

Crucially, this acceptance-rejection criterion proves that the output probability distribution is **mathematically identical** to sampling directly from the target model $M_p$ alone—achieving **zero quality degradation** while delivering **2x to 3x wall-clock decoding speedups** on memory-bound workloads.

## 5. Post-Training Inference Quantization: GPTQ, AWQ, and GGUF

Compressing pretrained weights from 16-bit floating point (FP16/BF16) to 4-bit or 8-bit formats shrinks VRAM footprints by up to **4x** and speeds up memory-bandwidth-bound token generation proportionally. Three post-training quantization (PTQ) standards dominate local and cloud deployment:

| Quantization Format | Core Algorithm / Design | Calibration Requirement | Key Hardware & Accuracy Property |
| :--- | :--- | :--- | :--- |
| **GPTQ** (Frantar et al., 2022) | Layer-wise approximate second-order Hessian error compensation (Optimal Brain Quantization) | ~128 calibration samples | High compression to 4-bit/3-bit with fast GPU Marlin/ExLlama kernels; can slightly overfit calibration domain |
| **AWQ** (Lin et al., 2023) | Protects top **1% salient weights** identified via **activation magnitudes** using per-channel scaling | Small activation calibration set | Avoids mixed-precision hardware complexity; stronger out-of-distribution generalization than GPTQ |
| **GGUF** (`llama.cpp`) | Self-contained binary format with k-quant mixed block scales (`Q4_K_M`, `Q5_K_M`, `Q8_0`) | None (or optional importance matrix `imatrix`) | First-class CPU, Apple Silicon, and hybrid CPU+GPU layer offloading on consumer 4GB–8GB GPUs |

A key insight of **AWQ (Activation-Aware Weight Quantization)** is that weight importance is governed by **input activation magnitude** rather than weight magnitude alone: scaling up the top **1%** of channels driven by large activations before 4-bit rounding (and inversely scaling activations) preserves model perplexity without requiring special mixed-precision matrix multiplication kernels. Meanwhile, **GGUF** embeds model metadata, vocabulary/tokenizer tables, and block-quantized tensors inside one portable binary file, enabling smooth local execution even on 4GB VRAM laptops by offloading selected Transformer layers to GPU while keeping remaining layers in system RAM.

# Modern Transformer Architectures and Attention Mechanics

## 1. Scaled Dot-Product and Multi-Head Attention

The Transformer architecture, introduced by Vaswani et al. in 2017 ("Attention Is All You Need"), replaced recurrent sequence models with pure self-attention layers capable of modeling long-range dependencies in constant sequential depth. Given query matrix $Q \in \mathbb{R}^{n \times d_k}$, key matrix $K \in \mathbb{R}^{m \times d_k}$, and value matrix $V \in \mathbb{R}^{m \times d_v}$, scaled dot-product attention is computed as:

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$

The scaling factor $\frac{1}{\sqrt{d_k}}$ is mathematically necessary for training stability. Assuming the components of $q$ and $k$ are independent random variables with mean $0$ and variance $1$, their dot product $q \cdot k = \sum_{i=1}^{d_k} q_i k_i$ has mean $0$ and variance $d_k$. For large $d_k$, unscaled dot products grow large in magnitude, pushing the softmax function into saturated regions where gradients approach zero. Dividing by $\sqrt{d_k}$ restores unit variance ($\text{Var} = 1$) prior to softmax normalization.

Instead of performing a single attention projection, Multi-Head Attention (MHA) projects inputs into $h$ parallel representation subspaces using learned matrices $W_i^Q, W_i^K \in \mathbb{R}^{d_{\text{model}} \times d_k}$ and $W_i^V \in \mathbb{R}^{d_{\text{model}} \times d_v}$, with $d_k = d_v = d_{\text{model}} / h$:

$$\text{MHA}(Q, K, V) = \text{Concat}(\text{head}_1, \dots, \text{head}_h)W^O$$

In the original 2017 specification, **Transformer-base** configured $N = 6$ encoder and decoder layers, $d_{\text{model}} = 512$, $h = 8$ attention heads ($d_k = 64$), and feed-forward inner dimension $d_{ff} = 2048$, totaling approximately 65 million parameters. **Transformer-big** scaled to $d_{\text{model}} = 1024$, $h = 16$ heads ($d_k = 64$), and $d_{ff} = 4096$, totaling 213 million parameters.

## 2. Positional Encodings: Sinusoidal, RoPE, and ALiBi

Because self-attention is permutation-equivariant with respect to token order, Transformers require explicit positional signals. Three primary mechanisms dominate academic and production LLMs:

### 2.1 Sinusoidal Positional Encoding
Vaswani et al. (2017) added deterministic trigonometric vectors to token embeddings using wavelengths forming a geometric progression from $2\pi$ to $10000 \cdot 2\pi$:

$$PE_{(pos, 2i)} = \sin\left(\frac{pos}{10000^{2i / d_{\text{model}}}}\right), \quad PE_{(pos, 2i+1)} = \cos\left(\frac{pos}{10000^{2i / d_{\text{model}}}}\right)$$

While sinusoidal embeddings allow linear transformations to express fixed offsets, additive absolute embeddings generalize poorly beyond their training context length.

### 2.2 Rotary Position Embedding (RoPE)
Introduced by Su et al. (2021) and adopted by Llama, Mistral, Qwen, and Gemma families, **RoPE** injects relative positional information directly into query and key vectors by rotating consecutive 2D coordinate pairs $(x_{2i}, x_{2i+1})$ by an angle $m \theta_i$ proportional to token position $m$:

$$\theta_i = \theta_{\text{base}}^{-2(i-1)/d_h}, \quad i \in \{1, 2, \dots, d_h / 2\}$$

Standard RoPE sets the base frequency to $\theta_{\text{base}} = 10,000$. Because a rotation matrix satisfies $R_{\Theta, m}^T R_{\Theta, n} = R_{\Theta, n-m}$, the dot product $(R_{\Theta, m} q_m)^T (R_{\Theta, n} k_n)$ depends strictly on the relative token distance $(n - m)$ while preserving vector norms. To extend context windows from 8K to 128K tokens without losing high-frequency resolution, modern models increase the RoPE base frequency—for example, Llama-3 scales $\theta_{\text{base}}$ from $10,000$ to $500,000$ (ABF / NTK-aware scaling), and YaRN combines wavelength-dependent temperature scaling with attention logit rescaling.

### 2.3 Attention with Linear Biases (ALiBi)
ALiBi (Press et al., 2022) removes positional embeddings from token representations entirely and adds a static, non-learned linear penalty $-m_h \cdot |i - j|$ to pre-softmax query-key scores, where $m_h$ is a head-specific geometric slope. ALiBi exhibits strong zero-shot length extrapolation but is less flexible for long-range needle retrieval than extended RoPE.

## 3. Architectural Refinements: Pre-LN, RMSNorm, and SwiGLU

Modern decoder-only LLMs differ systematically from the 2017 encoder-decoder blueprint in normalization and feed-forward design:

| Component | Original Transformer (2017) | Modern LLM Standard (Llama / Gemma) | Primary Benefit |
| :--- | :--- | :--- | :--- |
| Normalization Placement | Post-LN (`x + Sublayer(x)` then LN) | Pre-LN (`x + Sublayer(Norm(x))`) | Eliminates warmup fragility and gradient explosions at depth |
| Normalization Formula | LayerNorm (mean + variance) | RMSNorm (root-mean-square only) | Removes mean-centering, cutting norm compute overhead by 7–10% |
| FFN Activation | ReLU 2-matrix MLP ($4 d_{\text{model}}$) | SwiGLU 3-matrix gated MLP ($\frac{8}{3} d_{\text{model}}$) | Consistent perplexity and benchmark gains at equal parameter budget |
| Positional Signal | Additive Sinusoidal PE | Multiplicative RoPE on $Q, K$ | Clean relative distance decay and context extension |

**RMSNorm** (Zhang & Sennrich, 2019) hypothesizes that LayerNorm's re-scaling invariance matters more than re-centering invariance, computing:

$$\text{RMSNorm}(x) = \frac{x}{\sqrt{\frac{1}{d}\sum_{i=1}^{d} x_i^2 + \epsilon}} \odot g$$

**SwiGLU** (Shazeer, 2020) replaces the standard two-projection feed-forward network with a gated linear unit using the SiLU (Swish-1) activation $\text{SiLU}(z) = z \cdot \sigma(z)$:

$$\text{SwiGLU}(x) = (\text{SiLU}(x W_{\text{gate}}) \odot x W_{\text{up}}) W_{\text{down}}$$

Because SwiGLU introduces three weight matrices instead of two, models scale the intermediate hidden dimension from $4 d_{\text{model}}$ down to $\frac{2}{3} \cdot 4 d_{\text{model}} = \frac{8}{3} d_{\text{model}}$ (typically rounded to a multiple of 256 for Tensor Core alignment) so total FFN parameter counts remain matched.

## 4. KV-Cache Memory Complexity, MQA, and GQA

During autoregressive generation, recomputing keys and values for all prior tokens at every decoding step would incur $O(N^2)$ compute per generated token. Instead, inference engines cache prior $K$ and $V$ tensors across all $L$ transformer layers in GPU High-Bandwidth Memory (HBM). The KV-cache memory footprint per token across all layers is given by:

$$\text{Memory}_{\text{KV/token}} = 2 \times L \times n_{kv} \times d_h \times b_{\text{bytes}}$$

where the factor of $2$ accounts for both Key and Value tensors, $L$ is the number of layers, $n_{kv}$ is the number of key-value heads, $d_h$ is the head dimension, and $b_{\text{bytes}}$ is the precision width (`2` bytes for FP16/BF16, `1` byte for FP8).

Consider a concrete **70B-class decoder model** with $L = 80$ layers, $n_q = 64$ query heads, $d_h = 128$, running in FP16 ($b_{\text{bytes}} = 2$):
- **Standard Multi-Head Attention (MHA, $n_{kv} = 64$)**: Each token consumes $2 \times 80 \times 64 \times 128 \times 2 = 2,621,440$ bytes ($\approx 2.50\text{ MiB}$). For a single sequence of length $8,192$ tokens (batch size 1), the KV cache alone requires **$20.0\text{ GiB}$** of VRAM.
- **Grouped-Query Attention (GQA, Ainslie et al., 2023, $n_{kv} = 8$)**: Groups 8 query heads to share each KV head (an 8:1 query-to-KV ratio). Per-token KV memory drops by exactly **8x** to $327,680$ bytes ($\approx 0.3125\text{ MiB}$), cutting an 8,192-token sequence's KV cache from $20.0\text{ GiB}$ down to **$2.5\text{ GiB}$** while matching MHA quality within 0.1–0.3% on downstream tasks.
- **Multi-Query Attention (MQA, Shazeer, 2019, $n_{kv} = 1$)**: All query heads share a single K and V head, shrinking KV-cache memory by **64x** ($0.039\text{ MiB}$/token), though extreme head sharing can cause minor quality degradation and training instability compared to GQA.

Because decoding is heavily memory-bandwidth bound, reducing KV-cache size via GQA directly accelerates token generation latency and increases maximum concurrent batch size—a bottleneck further addressed at the serving allocator layer by PagedAttention (see Document 05).

## 5. IO-Aware Exact Attention: FlashAttention and FlashAttention-2

Standard attention materializes the full $N \times N$ attention score matrix $S = QK^T / \sqrt{d_k}$ and probability matrix $P = \text{softmax}(S)$ in GPU HBM, requiring $O(N^2)$ memory and causing severe memory-bandwidth bottlenecks even when Tensor Cores are underutilized.

**FlashAttention** (Dao et al., 2022) computes mathematically **exact** self-attention—with zero approximation—while reducing HBM memory complexity from $O(N^2)$ to **$O(N)$**. It achieves this via two techniques:
1. **Tiling in Fast On-Chip SRAM**: Blocks of $Q, K, V$ are streamed from slow HBM (e.g., 1.5–3.3 TB/s) into fast on-chip SRAM (~19 TB/s, ~20 MB capacity on A100) so attention scores are computed, normalized, and accumulated without ever writing the $N \times N$ matrix back to HBM.
2. **Online Softmax Rescaling**: Maintains running block-wise row maxima $m_i$ and normalization denominators $\ell_i$, rescaling partial outputs on the fly as new key-value blocks arrive, and recomputes attention tiles during backpropagation instead of storing $P$.

**FlashAttention-2** (Dao, 2023) improved thread-block scheduling by: (a) minimizing non-matmul FLOPs (which are up to 16x slower than Tensor Core matmuls on A100), (b) parallelizing across the **sequence length** dimension in addition to batch and head dimensions for high occupancy on long contexts, and (c) partitioning warps across $Q$ rather than $K/V$ to avoid inter-warp shared-memory synchronization. These optimizations deliver roughly a **2x speedup** over FlashAttention-1, reaching 50–73% of theoretical peak FP16/BF16 FLOPs on NVIDIA A100 GPUs.

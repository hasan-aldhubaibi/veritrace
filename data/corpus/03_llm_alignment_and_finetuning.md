# LLM Fine-Tuning, Parameter Efficiency, and Alignment Methods

## 1. Memory Bottlenecks of Full Fine-Tuning

Adapting a pretrained Large Language Model to specialized instructions or domain reasoning via **Full Fine-Tuning** updates every weight parameter $\Phi$. While conceptually straightforward, mixed-precision training with the **AdamW** optimizer creates prohibitive GPU memory requirements:
- **FP16/BF16 Model Weights**: $2$ bytes per parameter
- **FP16/BF16 Gradients**: $2$ bytes per parameter
- **FP32 Master Weight Copies**: $4$ bytes per parameter
- **AdamW First and Second Moment States ($m, v$ in FP32)**: $4 + 4 = 8$ bytes per parameter

Summing these components yields **$16$ bytes per trainable parameter** before accounting for intermediate activations or KV caches. Consequently, full fine-tuning a 7-billion-parameter model consumes roughly **$112\text{ GiB}$** of optimizer and weight memory alone, while a 70B model exceeds **$1.1\text{ TiB}$**—requiring multi-node GPU clusters.

## 2. Low-Rank Adaptation (LoRA)

**LoRA** (Hu et al., 2021) hypothesizes that task-specific weight updates during adaptation reside in a low "intrinsic rank" subspace. Rather than updating a frozen pretrained weight matrix $W_0 \in \mathbb{R}^{d \times k}$, LoRA injects a trainable rank-decomposition branch $\Delta W = B A$, where $B \in \mathbb{R}^{d \times r}$, $A \in \mathbb{R}^{r \times k}$, and rank $r \ll \min(d, k)$:

$$h = W_0 x + \frac{\alpha}{r} B A x$$

Here, $\alpha$ is a constant scaling hyperparameter (commonly $\alpha = 2r$ or $\alpha = r$) that stabilizes learning-rate tuning when varying rank $r$. At initialization, $A$ is drawn from a zero-mean Gaussian $\mathcal{N}(0, \sigma^2)$ while **$B$ is initialized to exact zeros**, ensuring $\Delta W = BA = 0$ at step 0 so training begins cleanly from the exact pretrained function.

### Parameter Count Mathematics
For a single adapted linear layer of dimension $d \times k$, full fine-tuning updates $d \cdot k$ parameters, whereas LoRA trains only:

$$P_{\text{LoRA}} = r \cdot (d + k)$$

Consider a concrete example: adapting a $4096 \times 4096$ projection matrix with rank **$r = 16$**:
- Full matrix size: $4096 \times 4096 = 16,777,216$ parameters.
- LoRA adapter size: $16 \times (4096 + 4096) = 131,072$ parameters.
- Compression factor: $16,777,216 / 131,072 = \mathbf{128\times}$ fewer trainable parameters (**0.78125%** of the original layer).

A major deployment advantage of LoRA is **zero inference latency overhead**: once training completes, the adapter weights can be linearly merged directly into the base matrix via $W_{\text{merged}} = W_0 + \frac{\alpha}{r}BA$, preserving identical inference FLOPs to the original model. Applying LoRA across all linear attention and FFN projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`) closely matches full fine-tuning accuracy.

## 3. Quantized LoRA (QLoRA)

**QLoRA** (Dettmers et al., 2023) pushed memory efficiency further by demonstrating that a **65-billion-parameter model** can be fine-tuned on a single **48 GB GPU** (and a 7B model within ~6 GB VRAM) without degrading 16-bit full-precision task performance. QLoRA freezes the base weights in 4-bit precision and backpropagates gradients strictly through the frozen quantized weights into BF16 LoRA adapters, combining three architectural innovations:

1. **4-bit NormalFloat (`NF4`) Data Type**: Pretrained neural network weights typically follow a zero-mean normal distribution $\mathcal{N}(0, \sigma^2)$. Unlike uniform 4-bit integers (`INT4`) or floating point (`FP4`), `NF4` is an information-theoretically optimal quantile quantization format where each of the 16 discrete bins carries an equal expected number of values under a standard normal distribution (with an exact zero representation for zero-padding and sparse weights).
2. **Double Quantization (DQ)**: Standard blockwise 4-bit quantization stores one 32-bit FP32 scaling constant per block of 64 weights, adding $32 / 64 = 0.50\text{ bits}$ of metadata overhead per parameter. Double Quantization quantizes those first-level scaling constants themselves into 8-bit FP8 using a second-level block size of 256, cutting metadata overhead from **$0.50\text{ bits/param}$ down to $0.127\text{ bits/param}$**—a saving of **$0.373\text{ bits/param}$**, or roughly **$3.0\text{ GB}$** on a 65B model.
3. **Paged Optimizers**: Exploits NVIDIA Unified Memory to automatically page AdamW optimizer states from GPU VRAM to host CPU RAM during temporary memory spikes (such as long-sequence mini-batches), preventing fatal Out-Of-Memory crashes.

Notice the conceptual division between training-time quantization and serving-time quantization: QLoRA uses `NF4` + Double Quantization to minimize **training** VRAM while dequantizing to BF16 during forward/backward matmuls, whereas post-training schemes like GPTQ and AWQ (Document 05) optimize static **inference** throughput and latency.

## 4. Post-Training Alignment: SFT, RLHF (PPO), DPO, and GRPO

Pretrained base models predict next tokens rather than reliably following human instructions or refusing unsafe or ungrounded prompts. Modern alignment applies a multi-stage post-training pipeline.

### 4.1 Supervised Fine-Tuning (SFT)
SFT minimizes standard autoregressive cross-entropy loss over curated `(prompt, ideal_response)` demonstrations, masking loss on prompt tokens so gradients update only response tokens. SFT teaches output formatting, citation style, and conversational structure, but cannot easily penalize subtle preference violations or hallucinations that look fluent.

### 4.2 RLHF with Proximal Policy Optimization (PPO)
Popularized by InstructGPT (Ouyang et al., 2022), classical **RLHF** operates in two phases after SFT:
1. **Reward Modeling**: Human annotators rank pairs of model completions $(y_w \succ y_l)$ for the same prompt $x$. A scalar Reward Model $r_\phi(x, y)$ is trained via the **Bradley-Terry preference objective**:
   $$\mathcal{L}_{\text{RM}} = -\mathbb{E}_{(x, y_w, y_l)}\left[\log \sigma\left(r_\phi(x, y_w) - r_\phi(x, y_l)\right)\right]$$
2. **PPO Policy Optimization**: The active policy $\pi_\theta$ is optimized to maximize reward minus a per-token **KL-divergence penalty** anchoring $\pi_\theta$ to the frozen SFT reference policy $\pi_{\text{ref}}$:
   $$\max_{\pi_\theta} \; \mathbb{E}_{y \sim \pi_\theta(\cdot|x)}\left[r_\phi(x, y) - \beta \, \mathbb{D}_{\text{KL}}\left(\pi_\theta(y|x) \,\|\, \pi_{\text{ref}}(y|x)\right)\right]$$
   The KL coefficient $\beta$ (typically $0.02$ to $0.10$) prevents **reward hacking** (exploiting flaws in the reward model with gibberish or sycophantic verbosity). Operationally, PPO is complex and memory-heavy because it holds **4 LLM-sized networks** concurrently: the trainable policy $\pi_\theta$, the frozen reference $\pi_{\text{ref}}$, the frozen reward model $r_\phi$, and a trainable critic/value network $V_\psi$.

### 4.3 Direct Preference Optimization (DPO)
**DPO** (Rafailov et al., 2023) proved mathematically that the optimal KL-constrained RLHF policy admits an exact closed-form relationship between reward and policy log-ratios:

$$r(x, y) = \beta \log \frac{\pi_\theta(y|x)}{\pi_{\text{ref}}(y|x)} + \beta \log Z(x)$$

Substituting this expression into the Bradley-Terry model cancels the intractable partition function $Z(x)$, eliminating both the separate Reward Model and the unstable PPO sampling loop in favor of a single supervised classification loss over preference pairs:

$$\mathcal{L}_{\text{DPO}}(\pi_\theta; \pi_{\text{ref}}) = -\mathbb{E}_{(x, y_w, y_l)}\left[\log \sigma\left(\beta \log \frac{\pi_\theta(y_w|x)}{\pi_{\text{ref}}(y_w|x)} - \beta \log \frac{\pi_\theta(y_l|x)}{\pi_{\text{ref}}(y_l|x)}\right)\right]$$

DPO requires only **2 models** in memory (trainable policy + frozen reference), stabilizes convergence, and pairs naturally with LoRA/QLoRA. Its main trade-off is being strictly offline unless paired with iterative on-policy preference generation.

### 4.4 Group Relative Policy Optimization (GRPO)
Introduced in DeepSeekMath and scaled in DeepSeek-R1 (Shao et al., 2024), **GRPO** streamlines online reinforcement learning (especially with verifiable mathematical, coding, or rule-based rewards) by **eliminating the separate critic/value network** entirely. For each prompt $q$, GRPO samples a group of $G$ candidate outputs $\{o_1, o_2, \dots, o_G\}$ from the old policy, computes scalar rewards $\{r_1, \dots, r_G\}$, and estimates each output's advantage by standardizing within the sampled group:

$$\hat{A}_i = \frac{r_i - \text{mean}(\{r_1, \dots, r_G\})}{\text{std}(\{r_1, \dots, r_G\}) + \epsilon}$$

By removing the value model (which otherwise equals the policy model in size), GRPO cuts RL training memory by roughly **50%** relative to PPO while preserving online exploration and KL regularization.

| Alignment Method | Models Held in Memory | Requires Explicit Reward Model? | Online Exploration? | Key Engineering Trade-Off |
| :--- | :--- | :--- | :--- | :--- |
| **SFT** | 1 (Policy) | No | No | Simple, fast; lacks negative preference signals |
| **RLHF (PPO)** | 4 (Policy, Ref, Reward, Critic) | Yes | Yes | Flexible online RL; high VRAM and tuning fragility |
| **DPO** | 2 (Policy, Ref) | No (implicit log-ratio) | No (offline) | Closed-form, stable; vulnerable to distribution shift |
| **GRPO** | 2–3 (Policy, Ref, optional RM) | Optional (supports verifiable rules) | Yes | Drops critic network (~50% lower RL memory than PPO) |

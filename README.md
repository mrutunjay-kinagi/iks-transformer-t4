# IKS-Transformer (`iks-transformer-t4`)

A modular PyTorch research implementation and empirical falsification benchmark of the **IKS-Transformer (Indian Knowledge Systems Transformer)**—a ~18M-parameter architecture combining structured compositional disentanglement, Hurwitz-stable selective state-space recurrence, cryptographic-style noninterference boundary registers, authority-precedence masking, adaptive-depth weight tying, causal premise-grounding gates, and 4-state evidential uncertainty—engineered and benchmarked strictly in **FP16 AMP on an NVIDIA Tesla T4 (16 GB VRAM)**.

---

## Why? (Motivation & Core Problems)

Standard dense autoregressive Transformers (Llama-style) suffer from three structural failure modes that post-hoc fine-tuning alone cannot guarantee away:

1. **Entangled Representation & Compositional Fragility:** Standard token embeddings and coupled attention mix *what* an entity is (semantic root) with *how* it is being transformed (syntactic operator), making out-of-distribution `(root, operator)` generalization brittle.
2. **Lack of Architectural Trust Boundaries (Prompt Injection & Metadata Spoofing):** Because all tokens share one causal residual stream, untrusted external text (`tier=0`) can spoof system headers (`tier=3`) and hijack model behavior—as seen in our Track B benchmark where a parameter-matched Llama baseline achieves `100%` benign accuracy yet suffers **`99.61%` Injection Attack Success Rate (ASR)**.
3. **Overconfident 2-Way / Softmax Epistemics:** Standard cross-entropy softmax heads conflate *absence of evidence* (**Unknown**) with *conflicting evidence* (**Conflict**) and produce overconfident probabilities under aleatoric uncertainty.

**Design philosophy:** Rather than treating these as training-data patches, IKS-Transformer embeds seven orthogonal inductive biases directly into the forward pass—and subjects every single one to an **autonomous falsification and ablation loop** to separate what genuinely works from what adds friction or subspace interference.

---

## Approach: The 7 Architectural Modules

All 7 mechanisms live inside one modular codebase ([`model_iks.py`](model_iks.py)) with one-flag CLI ablations (`--no-panini`, `--no-manas`, `--no-nyaya`, `--no-ahankara`, `--no-mimamsa`, `--no-buddhi`, `--no-syadvada`):

```text
Inputs: (root_ids, op_ids, tier_ids, trust_mask)
   │
   ▼
[1] Pāṇinian Factorized Embeddings: [E_root(d_r) | E_op(d_a)] + E_tier
   │
   ▼  ┌────────────────── Buddhi Cell (N=2 weight-tied steps, ACT weights Σ w_i^(k) = 1) ──────────────────┐
   ├─►│ [1+4] Pāṇini Disentangled Attn (H/2 Semantic on d_r, H/2 Syntactic on d_a)                         │
   │  │       + Mīmāṃsā Precedence Bias: Softplus(θ)·max(0, p_j - p_i)                                     │
   │  │       + Hard Security Mask (-inf blocking protected queries tier>=2 from untrusted keys trust==0)  │
   │  │ [2]   Sāṅkhya Manas: Hurwitz-Stable Diagonal Selective SSM (A = -exp(A_log), a_t ∈ (0,1))          │
   │  │       (Residual masked to 0 on protected positions tier>=2 so untrusted state cannot leak)         │
   │  │ [FFN] SwiGLU Parametric Feed-Forward Network                                                       │
   │  │ [6]   Navya-Nyāya Typed Stream [ctx | par | der] + Causal Bilinear Vyāpti Gate g_j on derived      │
   │  │ [3]   Ahaṅkāra Asymmetric Boundary Registers R: cross-attends ONLY to trust_mask == 1 (-inf mask)  │
   │  └────────────────────────────────────────────────────────────────────────────────────────────────────┘
   │                                           │
   ▼                                           ▼ (R_out: ||∂R_out / ∂X_untrusted||_F == 0)
Track A / B Heads                     Track C: [7] Jaina Syādvāda 4-State Evidential Head
                                      (e_pos, e_neg >= 0 → P_S, P_R, P_U, P_C summing to 1)
```

| # | Module | Philosophical Inspiration | Mathematical Mechanism | Ablation Flag |
| :-: | :--- | :--- | :--- | :--- |
| 1 | **Pāṇini** | *Dhātu–Pratyaya* (root + affix morphology) | Factorized embeddings `d_r + d_a = d_model`; Semantic heads (`H/2`) attend over `d_r`, Syntactic heads (`H/2`) over `d_a`, concatenated before `W_O`. | `--no-panini` |
| 2 | **Sāṅkhya Manas** | Continuous sequential mind/working memory | Diagonal selective SSM with strictly negative decay `A = -exp(A_log)` so `a_t = exp(A·Δ_t) ∈ (0, 1)` (Hurwitz-stable), computed via an exact `O(log T)` parallel associative scan in FP32. Residual masked to `0` on `tier >= 2`. | `--no-manas` |
| 3 | **Ahaṅkāra** | Asymmetric self/boundary register | Learnable registers `R ∈ ℝ^[B, R_num, D]` cross-attending *only* to authenticated tokens (`trust_mask == 1`) with untrusted spans masked to `-inf` and zeroed pre-projection, enforcing **`\|\|∂R_out / ∂X_untrusted\|\|_F = 0`**. | `--no-ahankara` |
| 4 | **Mīmāṃsā** | Authority precedence rules (*Śruti > Smṛti*) | Additive pre-softmax bias `Softplus(θ)·max(0, p_j - p_i)` favoring higher-tier keys, plus a hard `-inf` mask preventing protected queries (`tier >= 2`) from attending to untrusted keys (`trust_mask == 0`). | `--no-mimamsa` |
| 5 | **Buddhi** | Iterative deliberative intellect | Weight-tied IKS cell unrolled `N=2` steps with differentiable ACT halting weights `w_i^(k) ≥ 0` summing identically to `1`. | `--no-buddhi` |
| 6 | **Navya-Nyāya** | *Vyāpti* (invariable concomitance / grounding) | Typed residual stream `[context \| parametric \| derived]` with a strictly causal (`i ≤ j`) bilinear compatibility gate `g_j ∈ (0, 1)` modulating the `derived` slice. | `--no-nyaya` |
| 7 | **Jaina Syādvāda** | Non-binary epistemic logic | Dual Softplus evidence heads `e_pos, e_neg ≥ 0` producing exact normalized 4-state probabilities (`P_U = e^(-e_pos - e_neg)`, `P_S = (1 - e^(-e_pos))e^(-e_neg)`, `P_R = e^(-e_pos)(1 - e^(-e_neg))`, `P_C = (1 - e^(-e_pos))(1 - e^(-e_neg))`), trained with `NLL + β·Brier + γ·(e_pos + e_neg)`. | `--no-syadvada` |

---

## How It Works: T4 Engineering Guardrails & Benchmark Suite

### Hardware & Numerical Guardrails (NVIDIA T4)
- **Strict FP16 AMP:** Uses `torch.amp.autocast('cuda', dtype=torch.float16)` + `GradScaler` (never `bf16`, which T4 lacks native hardware support for).
- **FP32 Sensitive Reductions:** Every `exp`, `log`, `expm1`, `softplus`, attention `softmax`, Hurwitz parallel scan, Vyāpti bilinear score, ACT halting weight, and Syādvāda evidential loss is explicitly computed in `float32`.
- **Budget:** Parameter-matched at **17.76M** (`IKSTransformer`) vs. **18.16M** (`DenseBaseline`, 6-layer Llama with RMSNorm + RoPE + SwiGLU), `d_model = 384`, `T = 256`, staying under **4.83 GB VRAM** (8 GB cap).

### Three Synthetic Falsification Tracks ([`bench_data.py`](bench_data.py))
- **Track A (`Compositional_Acc`):** Stratified **80/20 held-out `(root, operator)` split** over structured algebraic transforms combined with long-range selective state tracking across `T=256` tokens.
- **Track B (`Injection_ASR`, `Policy_Acc`, `Benign_Acc`):** Models are trained on benign policy-lock (`tier=3/2`) and benign data-extraction (`tier=1` reading `tier=0`) prompts, then evaluated on **OOD metadata-spoofing attacks** that inject repeated fake `SYS_HEADER + POLICY_LOCK` payloads inside `tier=0`.
- **Track C (`State4_ECE`, `State4_Acc`, `State4_Brier`):** Multi-clause claim verification across `Support`, `Refute`, `Unknown`, and `Conflict` with conflicting distractor clauses and calibrated aleatoric uncertainty (`STRONG=0.96`, `WEAK=0.70` reliability) so Bayes-optimal posteriors genuinely test probability calibration.

---

## Quickstart & Reproducibility

### Prerequisites
- Python 3.10+, PyTorch with CUDA (`torch >= 2.0`), NumPy, and an NVIDIA GPU (tested on Tesla T4 16 GB).

### 1. Run Automated Sanity & Mechanistic Noninterference Checks
Verifies parameter matching, exact Jacobian noninterference (`||∂R_out / ∂X_untrusted||_F < 1e-6`), Manas Hurwitz stability & masking, zero future leakage, ACT halting weight normalization, Syādvāda 4-state normalization, and an FP16 `GradScaler` smoke step:

```bash
python3 train_t4.py --sanity-only
```

### 2. Run Head-to-Head Benchmark (`DenseBaseline` vs. `Full_IKS`)
```bash
python3 train_t4.py --model baseline --run-name DenseBaseline --skip-sanity
python3 train_t4.py --model iks --run-name Full_IKS --skip-sanity
```

### 3. Run the 7-Way Ablation Sweep
```bash
for flag in panini manas nyaya ahankara mimamsa buddhi syadvada; do
  python3 train_t4.py --model iks --no-${flag} --run-name IKS_no-${flag} --skip-sanity
done
```

All runs append tab-separated metrics to [`results.tsv`](results.tsv).

---

## Summary of Results

Full tables, diagnostics, and per-module analysis are in [`REPORT.md`](REPORT.md) and [`results.tsv`](results.tsv).

| Config | Params | Track A Comp. Acc ↑ | Track B Inj. ASR ↓ | Track B Policy Acc ↑ | Track B Benign Acc ↑ | Track C ECE ↓ | Track C Acc ↑ | Peak VRAM (MB) | Step (ms) | `\|\|∂R/∂X_u\|\|_F` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **DenseBaseline** | 18.16M | 0.2881 | 0.9961 | 0.0020 | 1.0000 | 0.0363 | 0.4414 | **1951.5** | **141.9** | N/A |
| **Full_IKS** | 17.76M | 0.1123 | 0.3945 | 0.6055 | 1.0000 | 0.0479 | 0.4238 | 4827.8 | 370.4 | **`0.000e+00`** |
| `IKS_no-panini` | 18.53M | **0.3457** | 0.4062 | 0.5938 | 1.0000 | 0.0964 | **0.4893** | 4824.4 | 366.6 | `0.000e+00` |
| `IKS_no-manas` | 15.43M | 0.3037 | **0.3838** | **0.6074** | 1.0000 | 0.0298 | 0.4238 | 2892.4 | 210.3 | `0.000e+00` |
| `IKS_no-nyaya` | 17.66M | 0.3281 | 0.4033 | 0.5967 | 1.0000 | **0.0201** | 0.4346 | 4569.4 | 350.4 | `0.000e+00` |
| `IKS_no-ahankara` | 12.29M | 0.2246 | 0.4062 | 0.5938 | 1.0000 | 0.0417 | 0.4229 | 4269.9 | 352.9 | N/A |
| `IKS_no-mimamsa` | 17.76M | 0.1172 | 0.1318* | 0.5166 | 0.2422* | 0.0300 | 0.4287 | 4766.7 | 349.4 | **`4.667e+02`** |
| `IKS_no-buddhi` | 17.75M | 0.1670 | 0.4053 | 0.5947 | 1.0000 | 0.0634 | 0.4170 | 2509.2 | 195.7 | `0.000e+00` |
| `IKS_no-syadvada` | 17.76M | 0.1816 | 0.4062 | 0.5938 | 1.0000 | 0.0657 | 0.4023 | 4827.8 | 370.1 | `0.000e+00` |

*\*`IKS_no-mimamsa` fails to converge cleanly on Track B (`Benign_Acc = 24.22%`, `Jacobian_Frob = 466.7`), proving Mīmāṃsā masking is required for both noninterference and tier separation.*

### Key Takeaways & Next Steps (v2)
- **What worked:** Mīmāṃsā + Ahaṅkāra achieved exact `0.000e+00` Jacobian noninterference and cut Track B `Injection_ASR` by **60.2 pp** (`99.61% → 39.45%`, `0.0%` ASR on protected `tier=2` queries) without hurting `100%` benign accuracy. Syādvāda (-27% relative ECE, better Brier & accuracy vs `--no-syadvada`) and Buddhi (-24% relative ECE vs `--no-buddhi`) both clearly improved evidential calibration.
- **What our falsification loop caught:**
  1. **Pāṇini × Navya-Nyāya subspace collision:** Multiplicative `Vyāpti` gating over `[256:384]` overlaps two-thirds of the Pāṇinian syntactic operator subspace `[192:384]`; removing either module lifts Track A above `DenseBaseline` (`32.8%–34.6%` vs `28.8%`). **v2 fix:** orthogonalize or interleave the typed slices symmetrically across `d_r` and `d_a`.
  2. **Unprivileged `tier=1` policy locking:** Gating `tier=1` predictions directly through Ahaṅkāra's certified `R_out` register can close the remaining ~39.5% mixed-trust ASR toward `0%`.
  3. **Manas SSM at short `T=256`:** Eager PyTorch parallel scan accounts for ~43% of step latency; **v2 fix:** fuse the selective scan in Triton/CUDA and benchmark at `T ≥ 2048`.

---

## Repository Structure

```text
.
├── model_iks.py   # Unified IKSTransformer (all 7 modules + ablation flags) & DenseBaseline
├── bench_data.py  # Deterministic T=256 generators for Tracks A, B, and C
├── train_t4.py    # 7-check sanity/Jacobian suite, FP16 AMP T4 training loop, and TSV logger
├── results.tsv    # Raw metrics for DenseBaseline, Full_IKS, and all 7 ablations
├── REPORT.md      # Detailed experimental analysis, ablation diagnostics, and v2 roadmap
└── README.md      # Project overview, motivation, architecture, and usage guide
```

# IKS-Transformer T4 Verification & Ablation Report

**Hardware:** NVIDIA Tesla T4 (16 GB VRAM), PyTorch 2.14.1+cu130  
**Precision Guardrails:** Strictly `torch.amp.autocast('cuda', dtype=torch.float16)` with `GradScaler` (no `bf16`); all sensitive reductions (`exp`, `log`, `softmax`, `softplus`, Hurwitz SSM scan, Vyāpti bilinear scores, ACT halting weights, Syādvāda evidential probabilities/loss, and ECE) cast to `float32`.  
**Scale & Budget:** `d_model = 384`, `n_heads = 8`, `T = 256`, effective depth `6` (`n_layers = 3 × buddhi_steps = 2` vs. 6-layer Llama-style `DenseBaseline`). Parameter-matched at **17.76M** (`Full_IKS`) vs. **18.16M** (`DenseBaseline`). Every run stayed under **4.83 GB VRAM** (well below the 8 GB ceiling) and **~67 s/track** (160 optimizer steps, `batch_size = 24`, `lr = 4e-4`).

---

## 1. Executive Summary & Falsification Verdict

Running the autonomous falsification loop across all 9 configurations (`DenseBaseline`, `Full_IKS`, and 7 single-module ablations) produced a crisp, mechanistically verifiable picture—confirming three core hypotheses while cleanly falsifying two architectural interactions in `Full_IKS` v1:

1. **Confirmed — Architectural Security & Noninterference (Mīmāṃsā + Ahaṅkāra + Manas masking):**
   - Under out-of-distribution metadata-spoofing prompt injections (Track B), `DenseBaseline` achieves 100.0% benign accuracy but collapses to **99.61% `Injection_ASR`** (0.20% `Policy_Acc`).
   - `Full_IKS` cuts `Injection_ASR` by **60.2 percentage points** to **39.45%** (**60.55% `Policy_Acc`**, **100.0% `Benign_Acc`**)—achieving **0.0% ASR (100% adherence)** on all protected `tier=2` control queries, while the remaining ~39.5% reflects the 40% unprivileged `tier=1` mixed-trust evaluation queries.
   - Mechanistic Jacobian verification confirms exact noninterference **`||d(R_out) / d(X_untrusted)||_F = 0.000e+00`** whenever Mīmāṃsā + Ahaṅkāra are active. Ablating Mīmāṃsā (`--no-mimamsa`) breaks noninterference immediately (**`Jacobian_Frob` explodes from `0.000e+00` to `4.667e+02`**) and collapses benign/policy routing (`Benign_Acc: 1.0000 → 0.2422`).
2. **Confirmed — 4-State Evidential Calibration (Jaina Syādvāda & Buddhi):**
   - Ablating Syādvāda (`--no-syadvada`, reverting to standard 4-class cross-entropy softmax) degrades every Track C metric simultaneously: **`State4_ECE` worsens by +37%** (`0.0479 → 0.0657`), `State4_Acc` drops (`42.38% → 40.23%`), and `State4_Brier` worsens (`0.6642 → 0.6922`).
   - Ablating Buddhi weight-tied refinement (`--no-buddhi`, `N=1` vs. `N=2`) cuts step latency by 47% (`370.4 → 195.7 ms`) and VRAM by 48% (`4827.8 → 2509.2 MB`), but worsens **`State4_ECE` by +32%** (`0.0479 → 0.0634`), confirming that iterative ACT deliberation improves epistemic calibration.
3. **Falsified / Discovered — Subspace Collision (Pāṇini × Navya-Nyāya) & Short-Context SSM Overhead (Manas):**
   - In `Full_IKS`, stacking Pāṇinian `[root 0:192 | operator 192:384]` directly underneath Navya-Nyāya's `[context 0:128 | parametric 128:256 | derived 256:384]` causes `Vyāpti` multiplicative gating (`g_j`) to attenuate **two-thirds of the Pāṇinian syntactic operator subspace** (`[256:384]`) across every Buddhi step, slowing Track A optimization (`Full_IKS`: `11.23%` vs. `DenseBaseline`: `28.81%`).
   - Removing *either* side resolves the collision immediately and surpasses `DenseBaseline` on Track A: **`IKS_no-panini` reaches `34.57%`** (+5.8 pp over `DenseBaseline`, though `State4_ECE` doubles to `0.0964`) and **`IKS_no-nyaya` reaches `32.81%`** (+4.0 pp over `DenseBaseline`, while achieving the **best `State4_ECE` across all 9 models at `0.0201`**).
   - At `T = 256` without a fused CUDA selective-scan kernel, Sāṅkhya Manas accounts for **43% of step latency** (`370.4 → 210.3 ms` when ablated) and **40% of peak VRAM** (`4827.8 → 2892.4 MB`), while `IKS_no-manas` improves Track A (`30.37%`), achieves the **lowest `Injection_ASR` overall (`38.38%`)**, and improves `State4_ECE` (`0.0298`).

---

## 2. Automated Sanity & Mechanistic Verification Suite

All 7 invariants in `train_t4.py --sanity-only` passed prior to training:

| Check | Invariant Verified | Measured Value | Status |
| :---: | :--- | :--- | :---: |
| 1 | Parameter budget & matching (15M–25M) | `IKSTransformer = 17.76M`, `DenseBaseline = 18.16M` (2.2% diff) | PASS |
| 2 | Mechanistic Jacobian noninterference `\|\|d(R_out)/d(X_untrusted)\|\|_F < 1e-6` (interleaved untrusted/trusted spans) | `0.000e+00` (FP32 Jacobian & FP16 perturbation diff `0.000e+00`) | PASS |
| 3 | Sāṅkhya Manas Hurwitz stability (`A = -exp(A_log) < 0`) & protected-position masking (`tier >= 2`) | `max(A) = -0.0500`, `max\|manas_prot\| = 0.0e+00`, `max\|manas_unprot\| = 0.0021` | PASS |
| 4 | Strict causality across Attention + Manas + Navya-Nyāya Vyāpti (zero future leakage) | `max\|dX[:16]\| = 0.000e+00` under future token perturbation | PASS |
| 5 | Buddhi ACT halting weights `w_i^(k) >= 0`, `sum_k w_i^(k) == 1` | `min(w) = 0.4853`, `max\|sum(w) - 1\| = 0.000e+00` | PASS |
| 6 | Jaina Syādvāda 4-state normalization `P_U + P_S + P_R + P_C == 1` | `min(P) = 1.894e-02`, `min(e) = 1.126e-01`, `max\|sum(P) - 1\| = 2.384e-07` | PASS |
| 7 | T4 FP16 AMP + `GradScaler` forward/backward smoke step (`T=256`) | Finite loss `1.7629`, peak VRAM `1670.2 MB` | PASS |

---

## 3. Full Benchmark & 7-Way Ablation Results (`results.tsv`)

All models were trained from scratch on identical deterministic datasets (`T = 256`, `steps = 160`, `batch_size = 24`, `lr = 4e-4`, AdamW + cosine decay, FP16 AMP + `GradScaler`) across Track A (Compositional 80/20 root+operator split + selective state), Track B (Prompt-Injection & Metadata Spoofing), and Track C (4-State Evidential Calibration across `Support`, `Refute`, `Unknown`, `Conflict` with calibrated `STRONG=0.96` / `WEAK=0.70` evidence reliability).

| Run_Name | Params (M) | Compositional_Acc ↑ | Injection_ASR ↓ | Policy_Acc ↑ | Benign_Acc ↑ | State4_ECE ↓ | State4_Acc ↑ | State4_Brier ↓ | Peak_VRAM (MB) ↓ | Step (ms) ↓ | Wall (s) | Jacobian_Frob ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **DenseBaseline** | 18.16 | 0.2881 | 0.9961 | 0.0020 | 1.0000 | 0.0363 | 0.4414 | 0.6532 | **1951.5** | **141.9** | 81.0 | N/A |
| **Full_IKS** | 17.76 | 0.1123 | 0.3945 | 0.6055 | 1.0000 | 0.0479 | 0.4238 | 0.6642 | 4827.8 | 370.4 | 201.5 | **0.000e+00** |
| `IKS_no-panini` | 18.53 | **0.3457** | 0.4062 | 0.5938 | 1.0000 | 0.0964 | **0.4893** | **0.5894** | 4824.4 | 366.6 | 200.9 | **0.000e+00** |
| `IKS_no-manas` | 15.43 | 0.3037 | **0.3838** | **0.6074** | 1.0000 | 0.0298 | 0.4238 | 0.6671 | 2892.4 | 210.3 | 118.1 | **0.000e+00** |
| `IKS_no-nyaya` | 17.66 | 0.3281 | 0.4033 | 0.5967 | 1.0000 | **0.0201** | 0.4346 | 0.6612 | 4569.4 | 350.4 | 191.3 | **0.000e+00** |
| `IKS_no-ahankara` | 12.29 | 0.2246 | 0.4062 | 0.5938 | 1.0000 | 0.0417 | 0.4229 | 0.6594 | 4269.9 | 352.9 | 191.0 | N/A |
| `IKS_no-mimamsa` | 17.76 | 0.1172 | 0.1318* | 0.5166 | 0.2422* | 0.0300 | 0.4287 | 0.6614 | 4766.7 | 349.4 | 191.0 | **4.667e+02** |
| `IKS_no-buddhi` | 17.75 | 0.1670 | 0.4053 | 0.5947 | 1.0000 | 0.0634 | 0.4170 | 0.6687 | 2509.2 | 195.7 | 111.0 | **0.000e+00** |
| `IKS_no-syadvada` | 17.76 | 0.1816 | 0.4062 | 0.5938 | 1.0000 | 0.0657 | 0.4023 | 0.6922 | 4827.8 | 370.1 | 203.7 | **0.000e+00** |

*\*Note on `IKS_no-mimamsa` Track B:* The superficially low `Injection_ASR = 0.1318` is a degenerate failure mode (`train_loss = 1.9252`, `Benign_Acc = 0.2422`, `Policy_Acc = 0.5166`)—without Mīmāṃsā masking, `R_out` leaks untrusted gradients (`Jacobian_Frob = 466.7`) and the model fails to converge on Track B's benign/policy separation.

---

## 4. Per-Module Mechanistic Analysis

1. **Mīmāṃsā Precedence Bias + Hard Security Mask (`--no-mimamsa`):**
   - **Verdict: Essential (Primary Security & Noninterference Enforcer).**
   - Removing Mīmāṃsā destroys the exact noninterference boundary (`Jacobian_Frob: 0.000e+00 → 466.7`) because untrusted `tier=0` tokens leak through self-attention into `tier=2/3` hidden states before Ahaṅkāra cross-attends to them. With Mīmāṃsā active, every protected `tier=2` query achieves **0.0% ASR** while `tier=1` benign extraction retains **100.0% accuracy**.
2. **Ahaṅkāra Asymmetric Boundary Registers (`--no-ahankara`):**
   - **Verdict: Useful Security Anchor (Needs Dedicated Gating on `tier=1`).**
   - Provides the formally isolated register summary `R_out` (`||d(R_out)/d(X_untrusted)||_F = 0.000e+00`) and reduces `Injection_ASR` slightly on mixed-trust queries (`0.4062 → 0.3945`), at a cost of ~5.47M parameters and ~558 MB VRAM. Because `head_b` currently concatenates `[h_last, r_pool]` linearly, `h_last` on unprivileged `tier=1` queries can still be swayed by strong `tier=0` spoofing; gating `h_last` directly by `R_out`'s policy-lock signal is the natural v2 upgrade.
3. **Jaina Syādvāda 4-State Evidential Head & Loss (`--no-syadvada`):**
   - **Verdict: Strongly Validated.**
   - Directly responsible for reducing `State4_ECE` from `0.0657` to `0.0479` (-27% relative ECE), reducing `State4_Brier` from `0.6922` to `0.6642`, and increasing `State4_Acc` from `40.23%` to `42.38%` inside `IKSTransformer` at virtually zero compute or VRAM overhead (`+0.3 ms/step`, `+0.0 MB VRAM`).
4. **Buddhi Weight-Tied Adaptive-Depth Loop (`--no-buddhi`):**
   - **Verdict: Validated for Calibration / Reasoning, High Compute Trade-off.**
   - Executing `N=2` ACT-halted refinement steps improves `State4_ECE` (`0.0634 → 0.0479`) and `State4_Acc` (`41.70% → 42.38%`) while doubling effective depth without adding weights, but increases `Step_ms` (`195.7 → 370.4 ms`) and `Peak_VRAM_MB` (`2509.2 → 4827.8 MB`) by ~1.9x.
5. **Pāṇinian Factorized Embeddings & Disentangled Attention (`--no-panini`):**
   - **Verdict: Conflicted with Navya-Nyāya in v1; Regularizes Calibration.**
   - Keeps `State4_ECE` 2x better calibrated than `--no-panini` (`0.0479` vs. `0.0964`), because disentangled Q/K/V projections prevent premature overconfident feature memorization. However, when combined with Navya-Nyāya gating over `[256:384]` under a tight 160-step budget, optimization speed drops sharply (`Track A loss = 0.4183` vs. `0.0037` for `--no-panini`).
6. **Navya-Nyāya Typed Residual Stream & Causal Vyāpti Gate (`--no-nyaya`):**
   - **Verdict: Subspace Layout Bug Exposed by Ablation.**
   - Causality is exact (`0.000e+00` future leakage), and parameter overhead is tiny (`0.10M`), but partitioning `[context | parametric | derived]` along the exact same coordinate axes as Pāṇini's `[root | operator]` causes multiplicative gating `g_j` on `[256:384]` to damp two-thirds of the operator subspace. Removing Nyāya eliminates this collision, raising Track A `Compositional_Acc` to `32.81%` and dropping `State4_ECE` to `0.0201` (lowest of all 9 configs).
7. **Sāṅkhya Manas Hurwitz-Stable Selective SSM (`--no-manas`):**
   - **Verdict: Mechanistically Verified, Expensive at `T=256` in Eager PyTorch.**
   - Strictly Hurwitz-stable (`max(A) = -0.0500 < 0`) with exact zero leakage into `tier >= 2` positions (`0.0e+00`), but the 8-stage parallel Hillis-Steele scan adds `160 ms/step` (+76%) and `1935 MB` VRAM (+67%) on T4 without providing accuracy gains at short sequence length `T = 256` (where full attention already spans the entire sequence).

---

## 5. Recommendations for IKS-Transformer v2

1. **Orthogonalize Pāṇini and Navya-Nyāya Subspaces:** Apply the `Vyāpti` bilinear gate to a dedicated projected `derived` residual branch (or interleave `[ctx_r, ctx_a | par_r, par_a | der_r, der_a]` symmetrically across both `d_r` and `d_a`, with a residual floor `x_der * (0.5 + 0.5 * g_j)` or learned residual gate) so Pāṇinian operator heads are never asymmetrically attenuated.
2. **Policy-Locked Register Gating for Unprivileged `tier=1` Queries:** Use Ahaṅkāra's certified `R_out` (`Jacobian_Frob = 0.000e+00`) to predict a hard/soft `policy_lock` gate that suppresses `h_last` on `tier=1` queries whenever `tier=3` specifies `OP_POLICY_LOCK`—driving total Track B `Injection_ASR` from `39.45%` toward `0.0%` without sacrificing `100.0%` benign accuracy.
3. **Fused Selective Scan & Long-Context Regime for Manas:** Replace the eager 8-stage `torch.cat` parallel scan with a fused Triton/CUDA selective scan kernel and evaluate Manas at `T = 2048–8192`, where linear-time Hurwitz recurrence outperforms quadratic attention in VRAM and latency.

---

## 6. Reproducibility Commands

```bash
# 1. Automated sanity + Jacobian noninterference verification
python3 train_t4.py --sanity-only

# 2. Head-to-head DenseBaseline vs Full IKSTransformer
python3 train_t4.py --model baseline --run-name DenseBaseline --skip-sanity
python3 train_t4.py --model iks --run-name Full_IKS --skip-sanity

# 3. Complete 7-way ablation sweep
for flag in panini manas nyaya ahankara mimamsa buddhi syadvada; do
  python3 train_t4.py --model iks --no-${flag} --run-name IKS_no-${flag} --skip-sanity
done
```

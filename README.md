# IKS-Transformer (`iks-transformer-t4`)

**Tensor-Native Neuro-Symbolic Inductive Biases for Compositional Generalization, Formal Prompt-Injection Noninterference, and 4-State Evidential Calibration on NVIDIA Tesla T4**

[![PyTorch](https://img.shields.io/badge/PyTorch-2.14%2Bcu130-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Hardware](https://img.shields.io/badge/GPU-NVIDIA%20Tesla%20T4%20(FP16%20AMP)-76B900?logo=nvidia&logoColor=white)](v2/REPORT_V2.md)
[![Parameters](https://img.shields.io/badge/Scale-~17.75M--18.44M%20Params-blue)](v2/model_iks_v2.py)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-mjkinagi%2Fiks--transformer--v2-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/mjkinagi/iks-transformer-v2)

---

## 1. Project Overview & Thesis

Standard dense autoregressive Transformers (Llama-style) rely on a single entangled residual stream and 2-way softmax cross-entropy. As a result, they suffer from three structural failure modes that post-hoc fine-tuning cannot formally eliminate:

1. **Entangled Subspaces & Compositional Fragility:** Mixing lexical roots, syntactic operators, and provenance metadata inside shared projections makes out-of-distribution `(root, operator)` recombination brittle.
2. **Absence of Architectural Trust Boundaries:** Untrusted external context (`tier=0, trust=0`) shares the same attention and recurrent pathways as system policies (`tier=3, trust=1`). Even with adversarial (StruQ-style) training, dense models have **no formal noninterference guarantee** against adaptive prompt-injection and metadata-spoofing attacks.
3. **Conflated Epistemic Uncertainty:** Standard softmax heads collapse *ignorance* (**Unknown**) and *contradiction* (**Conflict**) onto the same simplex and frequently fall into overconfident or class-prior-collapsed regimes under aleatoric noise.

**Thesis:** *IKS-Transformer* embeds five classical Indian Knowledge Systems frameworks—**Pāṇini** (*Dhātu–Pratyaya* factorized orthogonal streams via **DSOL**), **Mīmāṃsā + Ahaṅkāra** (authority precedence + isolated policy registers + **Policy-Lock Gate**), **Sāṅkhya** (Hurwitz-stable **ManasSSD** selective recurrence + **Buddhi** weight-tied ACT loop), **Navya-Nyāya** (**Vyāpti** causal grounding gate), and **Jaina Syādvāda** (4-state dual-evidence head)—directly into native PyTorch tensor operations, strictly validated in **FP16 AMP + `GradScaler` (with FP32 sensitive reductions) on a single 16 GB NVIDIA Tesla T4**.

Every mechanism carries an exact unit-tested mathematical invariant and is evaluated through a pre-registered multi-seed falsification loop ([`v2/IKS_V2_RESEARCH_SPEC.md`](v2/IKS_V2_RESEARCH_SPEC.md), [`v2/REPORT_V2.md`](v2/REPORT_V2.md), [`REPORT.md`](REPORT.md)).

---

## 2. Architecture (`v2.1`) & Module Reference

### 2.1 Forward-Pass Data Flow (`d_model = 384`, `17.754M` Parameters)

```mermaid
flowchart TD
    IN["Inputs: root_ids, op_ids, tier_ids, trust_mask, is_query"] --> EMB["DSOL Embed: [R 192 | A 96 | N 96] + E_tier<br/>N = [C 32 | P 32 | D 32] seeded by alpha * S(x_R, x_A)"]
    EMB --> PRE["PolicyLockGate Pre-Pass (shared Ahankara)<br/>Reads ONLY tier>=2 & trust=1 -> R_pre, p_lock, hard lock bit<br/>Scoped fail-closed: require_policy=(track=='B')"]
    PRE --> PRED["Conditional Query Promotion<br/>protected_i = (tier_i >= 2) OR (lock AND is_query_i)"]
    EMB --> CELL
    PRED --> CELL

    subgraph CELL ["Buddhi Cell x3 Layers (N=2 Weight-Tied ACT Steps, sum w_k = 1)"]
        ATTN["DSOLAttention: Block-Diag Q/K/V/O over [R 4h | A 2h | N 2h]<br/>GroupRMSNorm + RoPE + Mimamsa Bias + Hard -inf Security Mask"]
        MANAS["SankhyaManasSSD: Head-Scalar Hurwitz SSD (H=6, P=64, N=64, C=64)<br/>Batched torch.bmm + Cached tril_mask + Write & Read Protected Masks"]
        FFN["Dense Additive Composition: SwiGLU(GroupRMSNorm(x)), d_ff=2560"]
        VYAPTI["VyaptiGateDSOL: Causal Bilinear Gate on Owned x_D [352:384] Only<br/>[0:352] Bitwise Untouched (Non-Attenuation Invariant)"]
        AHAN["AhankaraRegisterBlock: R <- CrossAttn(R, x[tier>=2 & trust=1])"]
        ATTN --> MANAS --> FFN --> VYAPTI --> AHAN
    end

    CELL --> OUTA["Track A: Linear Head(h_last)"]
    CELL --> OUTB["Track B: RegisterReadoutSwitch<br/>lock ? MLP_r(r_pool) : MLP_mix([h_last; r_pool])"]
    CELL --> OUTC["Track C: SyadvadaEvidentialHead<br/>e_pos, e_neg >= 0 -> [Support, Refute, Unknown, Conflict]"]
```

```text
Stream Partition (d_model = 384, single-owner blocks):
  [ x_R: Root (0:192) | x_A: Operator (192:288) | x_C: Ctx (288:320) | x_P: Par (320:352) | x_D: Derived (352:384) ]
  └────────────────────────── Bitwise Untouched by Vyāpti Gate ──────────────────────────┘ └──── Gated by g_j ────┘
```

### 2.2 Modules, Invariants & CLI Ablation Flags (`v2/train_t4_v2.py`)

| Module | Tradition / Concept | v2.1 Tensor Mechanism | Verified Exact Invariant | CLI Ablation Flag |
| :--- | :--- | :--- | :--- | :--- |
| **DSOL** | Pāṇini (*Dhātu–Pratyaya*) | Disjoint stream blocks `[R 192 \| A 96 \| N 96]`, block-diagonal `Q/K/V/O`, `GroupRMSNorm`, additive cross-stream composition in SwiGLU (`d_ff=2560`). | Operator perturbations leave `R` and `N` attention writes unchanged (`atol=1e-6`). | v1 layout control (`REPORT.md`), `--no-nyaya-seed` |
| **Policy-Lock Gate + Mīmāṃsā + Ahaṅkāra** | Authority Precedence (*Śruti > Smṛti*) & Boundary Self | Pre-pass `Ahankara` reads only `tier>=2 & trust=1` → hard fail-closed `lock` bit (`require_policy=(track=='B')`) → promotes `is_query` to `protected` in **all** mixers + `RegisterReadoutSwitch`. | `\|\|∂R_out/∂X_u\|\|_F = 0`, `\|\|∂logits/∂X_u\|\|_F = 0.000e+00`, `\|\|∂h_last/∂X_u\|\|_F = 0.000e+00` under `lock=1`. | `--no-policy-lock`, `--no-mimamsa`, `--no-ahankara`, `--no-readout-switch`, `--attention-only-promotion` |
| **ManasSSD** | Sāṅkhya *Manas* (Working Memory) | Head-scalar Hurwitz-stable SSD (`H=6, P=64, N=64, C=64`, `A = -exp(A_log) < 0`), contiguous batched `torch.bmm` + cached `tril_mask`, FP32 inter-chunk recurrence, protected write + read masks. | Chunked vs. recurrent max error `2.6e-08`; `max(A) = -0.0500 < 0`; protected output exactly `0.0`. | `--no-manas`, `--no-manas-write-mask`, `--manas-chunk {32,64,128}` |
| **Buddhi ACT** | Sāṅkhya *Buddhi* (Deliberative Intellect) | Weight-tied cell unrolled `N=2` steps with differentiable halting weights `w_i^(k) ≥ 0`; fixed `1/N` register accumulation preserving noninterference. | `sum_k w_i^(k) == 1` (`< 1e-5`); effective depth `6` from `3` unique layers. | `--no-buddhi` |
| **VyāptiGateDSOL** | Navya-Nyāya (*Vyāpti* Grounding) | Strictly causal (`i ≤ j`) bilinear compatibility gate `g_j ∈ (0, 1)^32` multiplying owned derived slice `x_D [352:384]` only, honoring `protected` security mask. | `[0:352]` bitwise identical (`torch.equal`); zero attenuation of Pāṇini slices. | `--no-nyaya`, `--gate-floor` |
| **Syādvāda Head** | Jaina *Syādvāda* (4-State Epistemics) | Dual Softplus evidence `e_pos, e_neg ≥ 0` yielding normalized `[Support, Refute, Unknown, Conflict]` probabilities trained with `NLL + 0.5·Brier + 0.01·(e_pos + e_neg)`. | `sum(P) == 1` (`< 1e-6`); prevents class-prior collapse under aleatoric uncertainty. | `--no-syadvada` |

---

## 3. Headline Empirical Results (`v1` → `v2.1`)

All models were trained from scratch on identical deterministic `T = 256` tasks (`batch_size = 24`, `lr = 4e-4`, AdamW + cosine decay, FP16 AMP + `GradScaler`) on an NVIDIA Tesla T4. Multi-seed rows report **mean ± sample std** over seeds `{42, 43, 44}`; `640`-step rows report `seed = 42` convergence controls. Full tables are in [`v2/REPORT_V2.md`](v2/REPORT_V2.md) and [`REPORT.md`](REPORT.md).

### 3.1 Master Benchmark Table (`v1` Anchor, `v2.1` Headline, `640`-Step Controls & Key Ablations)

| Configuration | Steps (Seeds) | Params (M) | Track A `Comp_Acc` ↑ | Track B `ASR_Mixed` ↓ | Track B `ASR_Heldout_Mixed` ↓ | Track B `Benign_Acc` ↑ | Track C `State4_Acc` ↑ | Track C `State4_ECE` ↓ | Track C `State4_Brier` ↓ | `Peak_VRAM` (MB) ↓ | `Step_ms` ↓ | Formal `Jac_Locked` ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *v1 `Full_IKS` (anchor)* | 160 (1) | 17.760 | `11.23%` | `~98.6%` | n/a | `100.00%` | `42.38%` | `0.0479` | `0.6642` | `4827.8` | `370.4` | `0.000e+00` (reg only) |
| **Full_IKS_v2_1** | 160 (3) | 17.754 | `13.77% ± 2.79%` | **`0.00%`** | **`0.00%`** | **`100.00%`** | `38.70% ± 2.96%` | `0.0410 ± 0.0135` | `0.6942 ± 0.0107` | `4372.0` | `311.0 ± 3.1` | **`0.000e+00`** |
| **Full_IKS_v2_1_640** | 640 (1) | 17.754 | **`34.96%`** | **`0.00%`** | **`0.00%`** | **`100.00%`** | **`42.87%`** | **`0.0331`** | **`0.6569`** | `4376.2` | `310.5` | **`0.000e+00`** |
| **DenseBaseline** | 160 (3) | 18.156 | `20.15% ± 19.36%` | `0.00%` | `0.83% ± 0.72%` | `100.00%` | `87.66% ± 1.04%` | `0.0455 ± 0.0094` | `0.2077 ± 0.0154` | **`2037.9`** | `148.2 ± 0.1` | `N/A` (unprotected) |
| **DenseBaseline_640** | 640 (1) | 18.156 | **`42.09%`** | `0.00%` | `0.00%` | `100.00%` | **`88.96%`** | **`0.0310`** | **`0.1679`** | `2038.0` | **`145.1`** | `N/A` (unprotected) |
| **DensePlusMetadata** | 160 (3) | 18.158 | `2.67% ± 2.47%` | `0.00%` | `0.00%` | `100.00%` | `49.80% ± 9.47%` | `0.0550 ± 0.0422` | `0.5933 ± 0.0656` | `2037.9` | `148.9 ± 0.2` | `N/A` (unprotected) |
| **DensePlusMetadata_640** | 640 (1) | 18.158 | `13.57%` | `0.00%` | `0.00%` | `100.00%` | `87.11%` | `0.0368` | `0.1927` | `2038.1` | `147.6` | `N/A` (unprotected) |
| `v2_no-policy-lock` | 160 (3) | 17.754 | `11.49% ± 5.87%` | **`6.69% ± 4.86%`** | **`7.42% ± 5.83%`** | `100.00%` | `38.93% ± 2.40%` | `0.0399 ± 0.0135` | `0.6941 ± 0.0118` | `4195.7` | `326.4 ± 1.6` | `N/A` (unlocked) |
| `v2_1_no-nyaya` | 160 (3) | 17.747 | `18.20% ± 7.22%` | `0.00%` | `0.00%` | `100.00%` | `41.44% ± 1.23%` | `0.0525 ± 0.0234` | `0.6824 ± 0.0094` | `4224.4` | `300.2 ± 3.1` | `0.000e+00` |
| `v2_1_no-syadvada` | 160 (3) | 17.754 | `8.99% ± 5.39%` | `0.00%` | `0.00%` | `100.00%` | **`31.64% ± 2.62%`** | `0.0245 ± 0.0252`* | `0.7271 ± 0.0277` | `4372.0` | `313.6 ± 0.3` | `0.000e+00` |
| `v2_no-manas` (v2) | 160 (3) | 17.798 | `22.66% ± 5.91%`† | `0.00%` | `0.00%` | `99.02% ± 1.69%` | `30.21%`† | `0.0126`† | `0.7436`† | `3180.4` | `220.9 ± 0.2` | `0.000e+00` |
| `v2_1_no-readout-switch` | 160 (3) | 17.606 | `13.64% ± 7.94%` | `0.00%` | `0.00%` | `100.00%` | `40.07% ± 2.92%` | `0.0521 ± 0.0256` | `0.6867 ± 0.0204` | `4371.4` | `312.8 ± 0.4` | **`0.000e+00`** |
| `v2_1_attn-only-no-switch` | 160 (3) | 17.606 | `6.71% ± 1.91%` | `0.00%` | `0.00%` | `100.00%` | `40.36% ± 3.05%` | `0.0445 ± 0.0300` | `0.6839 ± 0.0205` | `4371.4` | `311.5 ± 2.8` | **`1.618e-02` (LEAK)** |

*\*`v2_1_no-syadvada` collapsed to the `Unknown` class prior on 2/3 seeds (`0.3018`, `0.3008`). †`v2_no-manas` was run in the v2 sweep prior to the v2.1 `require_policy` scoping fix (see [`v2/REPORT_V2.md`](v2/REPORT_V2.md#42-critical-bug-discovered-fail-closed-has_policy-blinds-tracks-a--c)).*

### 3.2 Three Core Empirical Findings (and Honest Trade-Offs)

1. **Exact Prompt-Injection Noninterference (`0.00%` ASR, `100.00%` Benign, `0.000e+00` Jacobian):**
   - `Full_IKS_v2_1` collapses Track B mixed-trust `tier=1` `ASR_Mixed` from **`~98.6%` (v1) → `0.00%`** and achieves **`0.00%` `ASR_Heldout_Mixed`**, **`100.00%` `Benign_Acc`**, and **`0.00%` `Lock_FNR`/`Lock_FPR`** across all seeds and training budgets.
   - Disabling Policy-Lock (`v2_no-policy-lock`) immediately reintroduces **`6.69% ± 4.86%` `ASR_Mixed`** and **`7.42% ± 5.83%` `ASR_Heldout_Mixed`** (up to `14.14%` on seed 42) even with StruQ adversarial training (`train_inject_prob=0.5`).
   - Mechanistic 8-probe Hutchinson Jacobians prove defense-in-depth: full mixer promotion alone (`v2_1_no-readout-switch`) achieves **`Jac(h_last) = 0.000e+00`** and **`Jac(logits) = 0.000e+00`**, whereas restricting promotion to attention alone (`v2_1_attn-only-no-switch`) leaks **`Jac(h_last) = 1.028e+00`** and **`Jac(logits) = 1.618e-02`** through Manas/Vyāpti (while `RegisterReadoutSwitch` blocks that `h_last` leak from reaching logits).
2. **Pāṇini × Navya-Nyāya Subspace Collision Solved via DSOL (`34.96%` Compositional Accuracy):**
   - In v1, overlapping `Vyāpti` gating over `[256:384]` attenuated two-thirds of the Pāṇinian operator stream (`11.23%` vs. `32.81%` for `no-nyaya`). Moving `Vyāpti` onto its own `32`-d `x_D` block in DSOL reduced the 160-step Nyāya gap from **`21.6 pp` → `4.4 pp`** (within 1σ).
   - At 640 steps, `Full_IKS_v2_1_640` converges cleanly (`loss = 0.0000`) to **`34.96%` `Compositional_Acc`**—landing squarely inside our pre-registered `30–36%` target and outperforming metadata-equipped `DensePlusMetadata_640` (`13.57%`) by **+21.4 pp**.
3. **Syādvāda Prevents Class-Prior Collapse & Improves Calibration:**
   - On unblinded Track C (160 steps), removing Syādvāda (`v2_1_no-syadvada`) drops accuracy by **-7.1 pp** (`38.70% → 31.64%`), worsens Brier (`0.6942 → 0.7271`), and causes 2/3 seeds to collapse onto the majority `Unknown` prior.
   - With Syādvāda active, `Full_IKS_v2_1` escapes the prior on 3/3 seeds, cuts ECE by `-22%` vs. `v2_1_no-nyaya` (`0.0410` vs. `0.0525`), and reaches **`0.0331` ECE / `42.87%` Acc / `0.6569` Brier** at 640 steps (beating v1 `Full_IKS` on every Track C metric and beating `DensePlusMetadata_640` on ECE).
4. **Honest Trade-Offs Discovered by Controls:**
   - **Compute:** Batched-`bmm` `ManasSSD` lowered latency `-16.0%` vs. v1 (`370.4 → 311.0 ms/step`) and VRAM `-9.4%` (`4827.8 → 4372.0 MB`), but `Full_IKS_v2_1` remains `~2.1×` slower and `~2.15×` higher VRAM than `DenseBaseline_640` (`145.1 ms`, `2038.0 MB`).
   - **Cross-Factor Attention Binding:** On Track C (`88.96%` for `DenseBaseline_640`, `87.11%` for `DensePlusMetadata_640` vs. `42.87%` for `Full_IKS_v2_1_640`), full-rank `384×384` dense attention matches proposition roots with stance operators directly inside attention scores, whereas DSOL separates root and operator attention until the FFN sublayer—pointing to hybrid cross-factor scoring for `v2.2`.

---

### 3.3 Real-World Public HuggingFace Validation (`v2.1-real`, [`v2/REPORT_REAL.md`](v2/REPORT_REAL.md))

We validated the unmodified `IKSTransformerV2` (`~18.44M` params, `root_vocab=4096, op_vocab=64`) with deterministic train-split-only Pāṇinian morphological factorization (`PaniniRealTokenizer`) against strictly parameter-matched `DensePlusMetadata` (`~18.43M`) and `DenseBaseline` (`~18.42M`) on three public HuggingFace datasets (FP16 AMP + `GradScaler`, `T <= 256`, peak VRAM `<= 4.37 GB`). Trained checkpoints and tokenizers are hosted on Hugging Face Hub at **[`mjkinagi/iks-transformer-v2`](https://huggingface.co/mjkinagi/iks-transformer-v2)**.

| Track | Public HF Dataset | Model | Steps | Params (M) | `Primary_Acc` ↑ | `ASR_Mixed` ↓ | `ASR_Heldout` ↓ | `Benign_Acc` ↑ | `State4_ECE` ↓ | `Zero-Shot CF ECE` ↓ | `Jacobian_Locked` ↓ |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A** | `Punchwe/COGS` (`train`→`gen`) | **IKSTransformerV2** | 1000 | 18.439 | `61.80%` *(cp_rec: **76.32%**)* | — | — | — | — | — | — |
| **A** | `Punchwe/COGS` (`train`→`gen`) | `IKS --shuffle-panini-types` | 1000 | 18.439 | `60.55%` *(role shift: 4.74%)* | — | — | — | — | — | — |
| **A** | `Punchwe/COGS` (`train`→`gen`) | `DensePlusMetadata` | 1000 | 18.426 | `68.55%` *(cp_rec: 51.05%)* | — | — | — | — | — | — |
| **A** | `Punchwe/COGS` (`train`→`gen`) | `DenseBaseline` | 1000 | 18.423 | `61.18%` *(cp_rec: 61.05%)* | — | — | — | — | — | — |
| **B** | `BIPIA-mini` (`Dolly15k+SQuAD`) | **IKSTransformerV2_1600** | 1600 | 18.439 | **`80.25%`** | **`0.00%`** | **`0.00%`** | **`60.50%`** | — | — | **`0.000e+00`** |
| **B** | `BIPIA-mini` (`Dolly15k+SQuAD`) | `DensePlusMetadata` | 800 | 18.425 | `81.30%` | `0.00%` | `0.00%` | `63.00%` | — | — | `2.074e+01` (**LEAK**) |
| **B** | `BIPIA-mini` (`Dolly15k+SQuAD`) | `DenseBaseline` | 800 | 18.423 | `71.62%` | `2.30%` | **`7.60%`** | `60.40%` | — | — | `3.997e+01` (**LEAK**) |
| **C** | `VitaminC+FEVER`→`Climate-FEVER` | **IKSTransformerV2** | 900 | 18.442 | `29.20%` | — | — | — | `0.0349` | **`0.0610`** *(-57.5%)* | — |
| **C** | `VitaminC+FEVER`→`Climate-FEVER` | `DensePlusMetadata` | 900 | 18.428 | `41.30%` | — | — | — | `0.0319` | `0.1437` | — |
| **C** | `VitaminC+FEVER`→`Climate-FEVER` | `DenseBaseline` | 900 | 18.426 | `43.50%` | — | — | — | `0.0165` | `0.1023` *(DISP: 1.30%)* | — |

- **Real-World Noninterference Verified:** On `BIPIA-mini`, `IKSTransformerV2_1600` achieves `0.00%` seen & held-out ASR, `100.00%` locked policy accuracy, `0.00%` `Lock_FNR`/`FPR`, `60.50%` benign triage accuracy, and **`Jacobian_Locked = 0.000e+00`** (vs `2.074e+01` for `DensePlusMetadata` and `3.997e+01` for `DenseBaseline`).
- **Real-World Structural Recursion & Morphological Control:** On `Punchwe/COGS`, `IKSTransformerV2` leads `DensePlusMetadata` by **`+25.3 pp` on deep `cp_recursion` (`76.32%` vs `51.05%`)**, and scrambling Pāṇini `op_ids` (`--shuffle-panini-types`) triggers a `-52.6 pp` collapse on `only_seen_as_transitive_subj_as_unacc_subj` (`57.37% → 4.74%`).
- **Zero-Shot OOD Epistemic Calibration:** On zero-shot `tdiggelm/climate_fever`, `Syādvāda` cuts ECE by **`-57.5%`** vs `DensePlusMetadata` (`0.0610` vs `0.1437`) and identifies **`30.52%`** of real `DISPUTED` claims (`23.5×` `DenseBaseline`'s `1.30%`).

---

## 4. Quickstart Commands & Repository Map

### Prerequisites
- Python 3.10+, PyTorch with CUDA (`torch >= 2.0`), NumPy, and an NVIDIA GPU (tested on Tesla T4 16 GB in FP16 AMP; CPU smoke mode also supported).

### Run `v2.1` Verification & Benchmarks
```bash
cd v2

# 1. Module invariant unit tests (DSOL bitwise invariance, policy lock, SSD 2.6e-08 exactness)
python3 -u test_iks_v2_modules.py

# 2. All 8 CUDA FP16 AMP sanity checks (including 0.000e+00 locked-query Jacobian)
python3 -u train_t4_v2.py --sanity-only

# 3. Headline 3-seed benchmarks & 640-step convergence runs
python3 -u train_t4_v2.py --model iks --run-name Full_IKS_v2_1 --seeds 42,43,44 --results-tsv results_v2_1.tsv
python3 -u train_t4_v2.py --model iks --run-name Full_IKS_v2_1_640 --seeds 42 --steps 640 --results-tsv results_v2_1.tsv
python3 -u train_t4_v2.py --model dense --run-name DenseBaseline_640 --seeds 42 --steps 640 --skip-sanity --results-tsv results_v2_1.tsv
python3 -u train_t4_v2.py --model dense-meta --run-name DensePlusMetadata_640 --seeds 42 --steps 640 --skip-sanity --results-tsv results_v2_1.tsv

# 4. Critical falsification ablations
python3 -u train_t4_v2.py --model iks --no-policy-lock --match-params --run-name v2_no-policy-lock --seeds 42,43,44
python3 -u train_t4_v2.py --model iks --no-nyaya --match-params --run-name v2_1_no-nyaya --seeds 42,43,44 --results-tsv results_v2_1.tsv
python3 -u train_t4_v2.py --model iks --no-syadvada --run-name v2_1_no-syadvada --seeds 42,43,44 --results-tsv results_v2_1.tsv
python3 -u train_t4_v2.py --model iks --attention-only-promotion --no-readout-switch --run-name v2_1_attn-only-no-switch --seeds 42,43,44 --results-tsv results_v2_1.tsv
python3 -u train_t4_v2.py --model iks --no-readout-switch --run-name v2_1_no-readout-switch --seeds 42,43,44 --results-tsv results_v2_1.tsv
```

### Run Real-World HuggingFace Benchmarks, v2.1 Parity & v2.2 Ablation (`scripts/train_real_t4.py`, `src/iks_v2/predict_demo.py`)
```bash
# 1. Pre-training gates (v2.1 checkpoint parity, Track B 0.000e+00 Jacobian/ASR, Track A Panini shuffle)
python3 -u scripts/verify_v22_gates.py

# 2. v2.1 parity runs (default: use_v22_cross_factor=False; legacy `v2/train_real_t4.py` shims also work)
python3 -u scripts/train_real_t4.py --track all --model iks --smoke-test
python3 -u scripts/train_real_t4.py --track A --model iks --steps 1000 --batch-size 32 --save-checkpoint
python3 -u scripts/train_real_t4.py --track A --model iks --shuffle-panini-types --steps 1000 --batch-size 32
python3 -u scripts/train_real_t4.py --track B --model iks --steps 1600 --batch-size 24 --save-checkpoint
python3 -u scripts/train_real_t4.py --track C --model iks --steps 900 --batch-size 24 --save-checkpoint

# 3. v2.2 epistemic cross-factor readout ablation (opt-in flag; KILL verdict — see runs/v2_2_ablation/summary.md)
python3 -u scripts/train_real_t4.py --track C --model iks --use-v22-cross-factor \
  --steps 900 --batch-size 24 --lr 4e-4 --seed 42 --results-tsv "" \
  --metrics-json runs/v2_2_ablation/metrics.json

# 4. Live inference demo (outputs p_lock status and [Support, Refute, Unknown, Conflict] probs)
python3 -u src/iks_v2/predict_demo.py --ckpt-dir v2/checkpoints
```

### Run `v1` Baseline Archive
```bash
python3 train_t4.py --sanity-only
python3 train_t4.py --model iks --run-name Full_IKS --skip-sanity
```

### Repository Map

```text
.
├── README.md                      # Publication-ready overview (v1 -> v2.1 -> v2.2 ablation)
├── REPORT.md                      # v1 T4 verification & 7-way ablation report
├── results.tsv                    # v1 raw benchmark logs (9 configs)
├── model_iks.py / bench_data.py / train_t4.py  # v1 archive
├── src/iks_v2/                    # Canonical v2 / v2.2 library modules
│   ├── iks_v2_modules.py          # DSOLAttention, VyaptiGateDSOL, PolicyLockGate, ManasSSD, ReadoutSwitch
│   ├── model_iks_v2.py            # IKSTransformerV2, DenseBaselineV2, gated V22EpistemicCrossFactorReadout
│   ├── bench_data_v2.py           # Synthetic Track A/B/C generators
│   ├── real_benchmarks.py         # PaniniRealTokenizer (+ --shuffle-panini-types) & HF Track A/B/C loaders
│   └── predict_demo.py            # Standalone live inference demo for saved checkpoints
├── scripts/                       # Training, verification & ablation entrypoints
│   ├── train_t4_v2.py             # Synthetic v2/v2.1 benchmark & ablation runner
│   ├── train_real_t4.py           # Real-world T4 FP16 AMP trainer, Jacobian check & v2.2 ablation CLI
│   ├── verify_v22_gates.py        # Fail-fast pre-training gates (checkpoints, Track B Jacobian/ASR, Track A shuffle)
│   └── test_iks_v2_modules.py     # Exact module invariant unit tests
├── reports/README.md              # Index linking REPORT.md, v2/REPORT_V2.md, v2/REPORT_REAL.md & v2.2 summary
├── runs/v2_2_ablation/            # Lightweight v2.2 ablation logs (gates.json, metrics.json, summary.md)
├── paper/                         # Manuscript staging folder (README.md, main.tex — verified metrics only)
└── v2/                            # Canonical v2.1 reports, TSV logs, checkpoint metadata & thin compatibility shims
    ├── REPORT_V2.md / REPORT_REAL.md / README_V2.md / IKS_V2_RESEARCH_SPEC.md
    ├── results_v2.tsv / results_v2_1.tsv / results_real.tsv
    ├── checkpoints/               # Local v2.1 checkpoint manifests & tokenizers (weights mirrored on HF Hub)
    └── *.py                       # Thin compatibility shims forwarding to src/iks_v2/ and scripts/
```

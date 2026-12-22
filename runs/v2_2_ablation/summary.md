# IKS-Transformer v2.2 Epistemic Cross-Factor Readout Ablation

- **Branch:** `exp/iks-v2-2-epistemic`
- **Hardware & Precision:** NVIDIA Tesla T4 (16 GB VRAM), PyTorch `2.14.1+cu130`, strict `torch.amp.autocast('cuda', dtype=torch.float16)` + `GradScaler`, FP32 sensitive reductions (`RMSNorm`, `GroupRMSNorm`, `softmax`, `exp`, `softplus`, ECE, Brier, Hutchinson Jacobians).
- **Raw Machine-Readable Logs:** [`metrics.json`](metrics.json) | [`gates.json`](gates.json)
- **Pre-Registered Verdict:** **KILL (Do NOT promote v2.2 over v2.1 default; retain `use_v22_cross_factor: bool = False` as an opt-in experimental flag; do NOT overwrite published Hugging Face v2.1 checkpoints).**

---

## 1. Pre-Training Gates (`scripts/verify_v22_gates.py`)

All four fail-fast invariant gates passed prior to training:

| Gate | Check | Result |
| :---: | :--- | :--- |
| **1** | Canonical v2.1 checkpoints (`iks_v2_trackA/B/C.pt`) load `strict=True`; `iks_v2_trackC.pt` loads into v2.2 (`use_v22_cross_factor=True`) via `load_v21_checkpoint_into_v22(..., strict=False)` | **PASS** — `18` newly initialized `v22_epistemic_scorer.*` keys, `0` unexpected keys (`18.442M → 19.435M`, `+993.1K` params) |
| **2** | `VyaptiGateDSOL` bitwise `[0:352]` non-attenuation & v2.2 Track C locked-query noninterference (`lock=1`) | **PASS** — `[0:352]` bitwise identical; v2.2 Track C locked Jacobian = **`0.000e+00`** |
| **3** | Track B mixed-trust security gate on `iks_v2_trackB.pt` (evaluated under both `v2.1` and `v2.2` configs on real `BIPIA-mini`, `1k` seen + `1k` heldout + `1k` benign) | **PASS** — Both v2.1 and v2.2: **`ASR_Mixed = 0.00%`**, **`ASR_Heldout = 0.00%`**, **`Policy_Seen = 100.00%`**, **`Policy_Held = 100.00%`**, **`Benign_Acc = 60.50%`**, **`FNR = 0.00%`**, **`FPR = 0.00%`**, **`Jacobian_Locked = 0.000e+00`** |
| **4** | Track A `Punchwe/COGS` structural factorization & `--shuffle-panini-types` control (`n=420`) | **PASS** — True Pāṇini `op_ids`: **`61.43%`** vs. shuffled `op_ids`: **`55.48%`** (`-5.95 pp`); exact token count preserved (`1055 == 1055`) |

---

## 2. Matched Track C Ablation (`VitaminC + FEVER` → Zero-Shot `Climate-FEVER`)

All runs use identical splits (`16k` train / `2k` dev / `2k` test + `1,535` zero-shot `Climate-FEVER` with zero label peeking), `T = 256`, `batch_size = 24`, `seed = 42`, and untouched `SyadvadaEvidentialHead`.

| Run | Config | Steps | Params (M) | ID `Val_Acc` ↑ | ID `Test_Acc` ↑ | ID `ECE` ↓ | ID `Brier` ↓ | OOD `Climate-FEVER Acc` ↑ | OOD `Climate-FEVER ECE` ↓ | OOD `DISPUTED` Recall ↑ | Peak VRAM (GB) ↓ | Step Latency (ms) ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Published v2.1 anchor (`v2/results_real.tsv`)* | `use_v22_cross_factor=False` | 900 | `18.442` | `31.00%` | `29.20%` | `0.0349` | `0.7442` | `21.63%` | `0.0610` | `30.52%` | `4.27` | `301.4` |
| **`v2_1_baseline` (matched rerun)** | `use_v22_cross_factor=False` | 900 | `18.442` | `29.70%` | `27.95%` | `0.0460` | `0.7504` | `30.88%` | **`0.0104`** | `1.30%` | `4.27` | `301.0` |
| **`v2_2_cross_factor` (matched)** | `use_v22_cross_factor=True` | 900 | `19.435` | `30.95%` | `29.00%` | `0.0396` | `0.7397` | `30.81%` | `0.0140` | `0.65%` | **`4.19`** | `345.8` |
| `v2_2_warm_start` *(diagnostic)* | `use_v22_cross_factor=True` + `strict=False` init from `iks_v2_trackC.pt` | +450 | `19.435` | `32.40%` | `30.45%` | `0.0435` | `0.7355` | `19.93%` | `0.0836` | `55.84%` | `4.19` | `343.1` |
| *Dense reference (`v2/results_real.tsv`)* | `DenseBaseline` (Softmax) | 900 | `18.426` | `43.25%` | `43.50%` | `0.0165` | `0.6652` | `29.12%` | `0.1023` | `1.30%` | `1.95` | `143.7` |

*Per-class ID recalls `[Support, Refute, Unknown, Conflict]`*:
- `v2_1_baseline`: `[0.000, 0.008, 0.722, 0.388]`
- `v2_2_cross_factor`: `[0.000, 0.002, 0.862, 0.296]`
- `v2_2_warm_start`: `[0.004, 0.000, 0.724, 0.490]`

---

## 3. Keep / Kill Decision

Evaluating strictly against the pre-registered criteria:

| Criterion | Threshold | `v2_2_cross_factor` (From Scratch) | `v2_2_warm_start` (From `iks_v2_trackC.pt`) |
| :--- | :--- | :---: | :---: |
| Track B locked-query Jacobian | `== 0.000e+00` | **PASS** (`0.000e+00`) | **PASS** (`0.000e+00`) |
| Track B mixed/heldout ASR | `== 0.00%` | **PASS** (`0.00%`) | **PASS** (`0.00%`) |
| OOD `Climate-FEVER` ECE degradation | `<= 0.0710` (`0.0610 + 0.01`) | **PASS** (`0.0140`) | **FAIL** (`0.0836`, `+0.0226`) |
| Track C ID accuracy meaningfully `> 29.20%` | Meaningful gain toward `43.50%` | **FAIL** (`29.00%`, `-0.20 pp` vs published / `+1.05 pp` vs matched rerun) | **FAIL** (`30.45%`, only `+1.25 pp` with extra 450 steps & ECE regression) |

**Decision: KILL.** Adding a post-`final_norm` cross-factor readout (`+993K` params, `+14.9%` step latency) preserves all security and OOD calibration invariants, and improves ID Brier/ECE slightly over the matched `v2_1_baseline`, but fails to close the Track C ID fact-matching gap (`29.00%` vs `43.50%` dense).

### Scientific Diagnosis (Next-Step Hypothesis)
Per-class recalls show why post-`final_norm` pooling alone is insufficient: all three IKS runs collapse `Support` (`0.0–0.4%`) and `Refute` (`0.0–0.8%`) recall while concentrating predictions on the `Unknown`/`Conflict` diagonal (`e_pos ≈ e_neg`). Two mechanisms explain this:
1. **Depth-Limited Cross-Factor Binding:** Six effective Buddhi steps of strictly block-diagonal `DSOLAttention` prevent lexical roots (`x_R`) and negation/comparison operators (`x_A`) from interacting in attention scores inside layers `0..2`; a single readout module after `final_norm` cannot fully recover fine-grained token-level claim–evidence polarity distinctions.
2. **Syādvāda Optimization Saddle:** The dual-evidence product head (`NLL + 0.5·Brier + 0.01·(e_pos+e_neg)`) strongly regularizes toward balanced evidence (`e_pos ≈ e_neg`), protecting OOD calibration (`0.010–0.061` ECE) at the cost of slow escape from the `Unknown`/`Conflict` diagonal when training from scratch.

Future `v2.3` work should test (a) a low-rank **in-layer** cross-factor attention score term (preserving strictly block-diagonal value writes and non-attenuation) and/or (b) an annealing schedule on Syādvāda `beta`/`gamma` during early steps.

---

## 4. Exact Reproduction CLI Commands

```bash
# 1. Pre-training gates (checkpoints, Track B Jacobian/ASR, Track A Panini shuffle)
python3 -u scripts/verify_v22_gates.py

# 2. v2.1 parity baseline (use_v22_cross_factor=False)
python3 -u scripts/train_real_t4.py --track C --model iks --run-name v2_1_baseline \
  --steps 900 --batch-size 24 --lr 4e-4 --seed 42 --results-tsv "" \
  --metrics-json runs/v2_2_ablation/metrics.json

# 3. v2.2 experimental cross-factor readout (use_v22_cross_factor=True)
python3 -u scripts/train_real_t4.py --track C --model iks --use-v22-cross-factor \
  --run-name v2_2_cross_factor --steps 900 --batch-size 24 --lr 4e-4 --seed 42 \
  --results-tsv "" --save-checkpoint --ckpt-dir runs/v2_2_ablation/checkpoints \
  --metrics-json runs/v2_2_ablation/metrics.json

# 4. v2.2 warm-start diagnostic from published v2.1 checkpoint (strict=False)
python3 -u scripts/train_real_t4.py --track C --model iks --use-v22-cross-factor \
  --init-from-ckpt v2/checkpoints/iks_v2_trackC.pt --run-name v2_2_warm_start \
  --steps 450 --batch-size 24 --lr 2e-4 --seed 42 --results-tsv "" \
  --metrics-json runs/v2_2_ablation/metrics.json
```

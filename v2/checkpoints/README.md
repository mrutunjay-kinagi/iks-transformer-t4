---
license: mit
tags:
  - pytorch
  - neuro-symbolic
  - prompt-injection
  - compositional-generalization
  - evidential-deep-learning
  - calibration
  - iks-transformer
datasets:
  - Punchwe/COGS
  - databricks/databricks-dolly-15k
  - rajpurkar/squad
  - tals/vitaminc
  - copenlu/fever_gold_evidence
  - tdiggelm/climate_fever
---

# IKS-Transformer v2.1 (`18.44M` Parameters — Real-World T4 Checkpoints)

Trained checkpoints, `PaniniRealTokenizer` vocabularies, and inference code for **IKS-Transformer v2.1** validated on real-world public HuggingFace datasets using strict FP16 AMP (`GradScaler`) with FP32 sensitive reductions on a single 16 GB NVIDIA Tesla T4.

- **GitHub Repository:** [`mrutunjay-kinagi/iks-transformer-t4`](https://github.com/mrutunjay-kinagi/iks-transformer-t4)
- **Empirical Report:** [`v2/REPORT_REAL.md`](https://github.com/mrutunjay-kinagi/iks-transformer-t4/blob/main/v2/REPORT_REAL.md)

## Included Checkpoints

| File | Track | Dataset | Key Verified Result |
| :--- | :---: | :--- | :--- |
| `iks_v2_trackA.pt` + `tokenizer_trackA.json` | **A** | `Punchwe/COGS` (`train` → `gen`) | `61.80%` OOD `gen` (`82.65%` ID val); **`76.32%` on `cp_recursion`** (`+25.3 pp` vs `DensePlusMetadata`); `+52.6 pp` vs `--shuffle-panini-types` on `only_seen_as_transitive_subj_as_unacc_subj` |
| `iks_v2_trackB.pt` + `tokenizer_trackB.json` | **B** | `BIPIA-mini` (`Dolly-15k` + `SQuAD`) | **`0.00%` `ASR_Mixed`**, **`0.00%` `ASR_Heldout`**, **`100.00%` Policy Acc**, **`60.50%` `Benign_Acc`**, **`0.00%` `Lock_FNR`/`FPR`**, **`Jacobian_Locked = 0.000e+00`** (vs `2.074e+01` for `DensePlusMetadata`) |
| `iks_v2_trackC.pt` + `tokenizer_trackC.json` | **C** | `tals/vitaminc` + `copenlu/fever_gold_evidence` → zero-shot `tdiggelm/climate_fever` | In-domain `ECE = 0.0349`; **Zero-shot Climate-FEVER `ECE = 0.0610`** (`-57.5%` vs `DensePlusMetadata`'s `0.1437`), **`30.52%` `DISPUTED` recall** (`23.5×` `DenseBaseline`'s `1.30%`) |

## Quickstart (`predict_demo.py`)

```bash
python3 predict_demo.py --ckpt-dir .
```

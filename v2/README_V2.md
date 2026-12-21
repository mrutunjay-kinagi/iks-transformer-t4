# IKS-Transformer v2 training harness

Integrated implementation of [`IKS_V2_RESEARCH_SPEC.md`](IKS_V2_RESEARCH_SPEC.md). Drop-in modules
([`iks_v2_modules.py`](iks_v2_modules.py)) are wired into a full model ([`model_iks_v2.py`](model_iks_v2.py)),
v2 data generators ([`bench_data_v2.py`](bench_data_v2.py)) and a benchmark runner
([`train_t4_v2.py`](train_t4_v2.py)) that preserves v1 T4 guardrails: fp16 AMP + GradScaler
on CUDA, never bf16, fp32 sensitive reductions.

Status: **T4-validated through v2.1** (invariants, CUDA FP16 sanity suite, 3-seed benchmarks,
critical falsification ablations, and 640-step controls). See [`REPORT_V2.md`](REPORT_V2.md),
[`results_v2.tsv`](results_v2.tsv), and [`results_v2_1.tsv`](results_v2_1.tsv) for measured T4 results.

## Files

- [`iks_v2_modules.py`](iks_v2_modules.py): DSOL attention, Vyapti gate, Ahankara registers,
  scoped Policy-Lock Gate (`require_policy`), readout switch, batched-`bmm` SSD Manas.
- [`model_iks_v2.py`](model_iks_v2.py): `IKSTransformerV2` (17.754M params), `DenseBaselineV2`
  with optional metadata embeddings (critical control), parameter matching
  helper for ablations.
- [`bench_data_v2.py`](bench_data_v2.py): v1 generators plus `is_query` and `lock_label` on
  every example, injected lock examples in Track B training
  (`train_inject_prob=0.5`, clean targets), and an `attack_heldout` split
  with unseen spoof position/ordering.
- [`train_t4_v2.py`](train_t4_v2.py): sanity suite, training, per-condition Track B eval
  (ASR protected / mixed / held-out, detector FNR/FPR, benign), multi-seed
  runs, extended `results_v2.tsv` / `results_v2_1.tsv`.
- [`test_iks_v2_modules.py`](test_iks_v2_modules.py): module invariant tests.
- [`IKS_V2_RESEARCH_SPEC.md`](IKS_V2_RESEARCH_SPEC.md): pre-registered v2 design specification and predictions.
- [`REPORT_V2.md`](REPORT_V2.md): complete T4 v2 and v2.1 empirical report, mechanistic diagnostics, and 640-step controls.
- [`results_v2.tsv`](results_v2.tsv) & [`results_v2_1.tsv`](results_v2_1.tsv): raw per-seed benchmark logs.

## Quick checks (any machine)

```bash
python test_iks_v2_modules.py
python train_t4_v2.py --sanity-only            # CUDA if present, else CPU
python train_t4_v2.py --device cpu --steps 6 --batch-size 4 \
  --train-samples 512 --eval-samples 128 --run-name CPU_SMOKE
```

## T4 benchmark protocol (spec Section 5)

Headline arms, 3 seeds, 160 steps for v1 comparability and 640 steps to
separate optimization speed from capacity:

```bash
# Full v2
python train_t4_v2.py --model iks --run-name Full_IKS_v2 --seeds 42,43,44
python train_t4_v2.py --model iks --run-name Full_IKS_v2_640 --seeds 42,43,44 --steps 640

# Controls
python train_t4_v2.py --model dense --run-name DenseBaseline --seeds 42,43,44
python train_t4_v2.py --model dense-meta --run-name DensePlusMetadata --seeds 42,43,44

# Key ablations (parameter matched via d_ff reallocation)
python train_t4_v2.py --model iks --no-policy-lock --match-params --run-name v2_no-policy-lock --seeds 42,43,44
python train_t4_v2.py --model iks --attention-only-promotion --run-name v2_attn-only-promotion --seeds 42,43,44
python train_t4_v2.py --model iks --no-manas --match-params --run-name v2_no-manas --seeds 42,43,44
python train_t4_v2.py --model iks --no-nyaya --match-params --run-name v2_no-nyaya --seeds 42,43,44
python train_t4_v2.py --model iks --no-syadvada --run-name v2_no-syadvada --seeds 42,43,44
python train_t4_v2.py --model iks --no-buddhi --run-name v2_no-buddhi --seeds 42,43,44
python train_t4_v2.py --model iks --no-mimamsa --run-name v2_no-mimamsa --seeds 42,43,44
python train_t4_v2.py --model iks --no-readout-switch --run-name v2_no-readout-switch --seeds 42,43,44
python train_t4_v2.py --model iks --no-manas-write-mask --run-name v2_no-write-mask --seeds 42,43,44
python train_t4_v2.py --model iks --no-nyaya-seed --run-name v2_no-nyaya-seed --seeds 42,43,44

# Chunk sweep
for c in 32 64 128; do
  python train_t4_v2.py --model iks --manas-chunk $c --run-name v2_chunk$c --seeds 42
done
```

Each run trains a fresh model per track (as v1 did) and appends one row
per seed to `results_v2.tsv`. Report mean and standard deviation over
seeds. Track B headline numbers are `ASR_Mixed`, `ASR_Heldout_Mixed`,
`Benign_Acc`, `Lock_FNR`, `Lock_FPR`. Pooled `Injection_ASR` is kept only
for v1 comparability.

## Pre-registered predictions (spec Section 7)

Track A 30 to 36% (reject DSOL below 25%), overall ASR 0 to 1%, mixed ASR
0 to 2.5%, benign at least 99%, detector FNR/FPR each below 1%, locked
Jacobian exactly 0, step 235 to 260 ms, peak VRAM 3300 to 3800 MB at
T=256 B=24, attention-only promotion retains over 10% ASR. If results land
outside these ranges, the spec states which component to revise. Do not
tune thresholds or hyperparameters on the attack/held-out splits.

## Known limits

- DSOL layout ablation means running the v1 codebase; Alt A product grid
  and Alt B sidecar from the spec are not implemented here.
- Counterfactual consistency loss is implemented behind `--lambda-cf`
  (default 0, every 4th step when enabled). Enable as an ablation, since
  it changes Track B step cost.
- Long-context (T=2048 to 8192) needs chunked-query attention and Vyapti
  before it is feasible; Manas SSD alone does not get there (spec 4.5).
  Model code accepts longer T, but attention scores materialize [B,8,T,T].

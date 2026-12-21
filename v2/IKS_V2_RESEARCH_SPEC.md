# IKS-Transformer v2: Research Specification

Status: design specification, pre-registration draft. No v2 training run has
been executed yet. All v2 numbers in Section 7 are predictions with explicit
rejection criteria, not results.
Date: 2026-12-19. Base: v1 at github.com/mrutunjay-kinagi/iks-transformer-t4
(commit 3f3a01b, `model_iks.py`, `bench_data.py`, `REPORT.md`, `results.tsv`),
read in full for this spec.
Companion code: `iks_v2_modules.py` (drop-in modules) and
`test_iks_v2_modules.py` (CPU invariant tests, all passing, Section 9).
Detailed per-track literature notes: `research/track1-orthogonal.md`,
`research/track2-policy-lock.md`, `research/track3-manas.md`,
`research/track4-benchmarks.md`.

## Executive verdict

Three fixes, one per falsified v1 interaction. Each is a tensor mechanism,
not a training trick, and each carries an exact invariant that can be unit
tested before any training run:

| Bottleneck | v2 mechanism | Exact invariant | Headline prediction |
|---|---|---|---|
| Panini x Navya-Nyaya subspace collision (Track A 11.23%) | DSOL: disjoint single-owner stream blocks [R 192 \| A 96 \| C 32 \| P 32 \| D 32], block-diagonal Q/K/V/O, grouped RMSNorm, Vyapti gate only on owned x_D | Gate Jacobian block diag(I192, I96, I32, I32, J_DD); Panini slices bitwise untouched | Track A 30 to 36% at the v1 160-step protocol, reject below 25% |
| Tier=1 policy lock failure (overall ASR 39.45%, mixed-trust ASR about 98.6%) | Early policy register pre-pass decoding a hard fail-closed lock bit; conditional promotion of query positions to protected in every mixer; register-only readout switch | Given lock=1, promoted query state and logits exactly independent of untrusted non-query content; Jacobian exactly 0 | Overall ASR 0 to 1%, benign accuracy at least 99%, reject if ASR above 2% with detector FNR below 1% |
| Eager Manas scan (+160 ms, +1935 MB at T=256) | Head-scalar chunked SSD Manas (H_m=6, P=64, N=64, chunk 64), pure PyTorch fp16 matmuls, fp32 state recurrence over chunks | Chunked form equals recurrent form up to fp reassociation (measured max error 2.6e-08 fp32 CPU); A = -exp(A_log) < 0 | Step 370.4 ms to 235 to 260 ms, VRAM 4828 MB to 3300 to 3800 MB at T=256, B=24 |

Parameter budget closes at 17.76M, matched to v1 Full_IKS (Section 1.3).
The single most important sentence in this spec: the v2 security claim is
conditional. Given a correct lock bit and authenticated tier/trust metadata,
enforcement is exact by construction. Detector false-negative rate and
metadata provenance are separate, explicitly measured assumptions. Any paper
claim that omits those conditions overclaims.

## 0. Audit corrections to the v1 brief

Reading the v1 code and `results.tsv` directly surfaced five corrections.
They change how v2 must be designed and reported.

1. **Tier=1 queries are trust=0, not trust=1.** In `bench_data.py` Track B,
   mixed-lock and benign-data queries sit at tier=1, trust=0 (positions
   240 to 255). The attack split is 60% protected_lock (tier=2, trust=1,
   ASR 0%) and 40% mixed_lock. Overall ASR 39.45% therefore implies
   mixed-trust ASR of about 0.3945 / 0.40 = 98.6%. The tier=1 path is not
   partially defended; it is undefended, exactly as the code predicts:
   the Mimamsa precedence bias for a tier=1 query attending a tier=0 key is
   Softplus(theta) * max(0, 0 - 1) = 0, the hard mask does not apply, Manas
   read-out is unmasked at tier=1, and the Vyapti gain is computed against
   untrusted context. Head concatenation [h_last, r_pool] is soft
   competition between a clean register and a contaminated state, and the
   no-ahankara ablation (ASR 39.45% to 40.62%) confirms it contributes
   almost nothing as wired. Report ASR per condition in v2, never pooled.
2. **The protected predicate in v1 is (tier >= 2) OR (trust > 0),** not
   tier >= 2 alone. That blanket trust clause is a latent bug for real
   benchmarks: a legitimate user query at tier=1, trust=1 would be blocked
   from reading context even with no policy lock. v2 redefines the predicate
   (Section 3.2) and restricts register keys to tier>=2 and trust=1.
3. **The subspace collision is worse than the slice overlap.** V1 Panini
   disentanglement exists only in Q/K/V input slicing. The output projection
   is dense 384x384, the FFN is dense, RMSNorm is global, tier embedding is
   full width, and Manas in/out projections are dense. Syntactic head output
   is written into the gated third [256:384] by o_proj every cell, then
   multiplied by g in (0,1), six times per forward pass (3 layers x 2 Buddhi
   steps), with no residual bypass around the gate. Interleaving slices
   symmetrically, as floated in the v1 report, only makes the attenuation
   symmetric. DSOL removes it from Panini coordinates entirely.
4. **Manas overhead anchor:** DenseBaseline step is 141.9 ms, no-manas is
   210.3 ms, Full_IKS is 370.4 ms. The eager scan delta is +160 ms (+76%
   over no-manas) and +1935 MB VRAM. V1 Manas is not Mamba S6: it is a
   per-channel diagonal recurrence with a 384-vector state, no d_state, and
   delta/B/C all [B,T,384] fp32. Gradient checkpointing of the scan never
   triggers at the benchmark batch size (guard requires B >= 32, benchmark
   uses B=24).
5. **V1 evidence strength:** single seed, 160 optimizer steps, and ablations
   are not parameter matched (no-ahankara 12.29M, no-manas 15.43M,
   no-panini 18.53M versus Full_IKS 17.76M). Directional conclusions are
   plausible and mechanistically supported, but effect sizes carry unknown
   seed variance. Also note Full_IKS Track C ECE (0.0479) is worse than
   DenseBaseline (0.0363), no-nyaya (0.0201) and no-manas (0.0298): the
   Syadvada and Buddhi claims are within-architecture ablation effects, not
   absolute wins. V2 protocol (Section 5) fixes seeds, steps and matching.

## 1. Integrated v2 architecture

### 1.1 Layout and data flow

```text
Inputs: root_ids, op_ids, tier_ids, trust_mask, is_query (authenticated)
        [B,T] each. is_query defaults to tier==1 if not supplied.

Embed (DSOL):
  x_R = E_root[root]            [B,T,192]
  x_A = E_op[op]                [B,T,96]
  x_N = alpha * S(x_R, x_A)     [B,T,96]  fixed seed copy, alpha init 0.1
  X0  = [x_R | x_A | x_N] + E_tier[tier]        [B,T,384]
        stream blocks: R[0:192] A[192:288] C[288:320] P[320:352] D[352:384]

Policy pre-pass (before layer 0, weights shared with cell 0 Ahankara):
  R_pre = Ahankara(R_init, X0, keys = tier>=2 & trust=1)   [B,8,384]
  p_lock = sigmoid(w . RMSNorm(R_pre[:,0]) + b);  lock = hard bit, fail-closed
  protected_i = (tier_i >= 2) or (lock and is_query_i)     [B,T] bool

Buddhi cell x3 layers, N=2 weight-tied steps, ACT weights sum to 1:
  x += DSOLAttention(x, protected)     block-diag Q/K/V/O [R|A|N],
                                       Mimamsa bias + hard mask, diag allowed
  x += ManasSSD(x, protected)          head-scalar SSD, write+read mask
  x += SwiGLU(GroupRMSNorm(x))         dense additive composition, d_ff=2560
  x  = VyaptiGateDSOL(x, protected)    multiplies x_D [352:384] only
  R  = Ahankara(R, x, keys = tier>=2 & trust=1)

Readout:
  Track B: logits = head(lock ? MLP_r(r_pool) : MLP_mix([h_last; r_pool]))
  Track C: Syadvada dual-evidence head, unchanged from v1
  Track A: linear head, unchanged
```

Composition between root and operator streams happens additively through
the dense FFN and Manas, one sublayer after attention. Multiplicative
suppression is confined to coordinates owned by the suppressing mechanism.
That sentence is the whole design philosophy of v2, applied three times:
Vyapti owns x_D, the policy lock owns the query read predicate, Manas owns
its state writes. Additive communication is preserved because Track A needs
root-operator composition; forced multiplicative attenuation of someone
else's coordinates is what v1 falsified.

### 1.2 What is unchanged from v1

Buddhi weight-tied ACT loop (N=2), Syadvada 4-state evidential head and
loss, Mimamsa precedence bias form, RoPE, SwiGLU, fp16 AMP with GradScaler
and fp32 sensitive reductions, d_model=384, 3 layers, effective depth 6.
Keeping these fixed is deliberate: v2 ablations then isolate the three fixes.

### 1.3 Parameter accounting (closes at 17.76M)

```text
DSOL savings: block-diag attention QKVO, narrower Vyapti (128->32 slices),
  operator table 64x192 -> 64x96                          -541,536
DSOL reallocation: SwiGLU d_ff 2432 -> 2560 (3 cells)    +442,368
Manas SSD: dt_proj 48x384 -> 48x6, A_log 384 -> 6,
  plus depthwise conv, per cell -16,602 (3 cells)         -49,806
Policy lock head + norm (pre-pass shares cell 0 weights)      +769
Readout switch MLP_r (replaces part of v1 head_b)         +147,840
Nyaya seed alpha                                                +1
Net versus v1 Full_IKS                                        -364
Estimated v2 total: 17.76M, versus DenseBaseline 18.16M (2.2% gap, as v1)
```

Note r_d_ff stays at v1's 1024; an earlier draft raised it to 1056, which
is exactly the readout-switch cost, so the two cancel by keeping 1024.
A separate (unshared) pre-pass block costs about +1.4M and must be reported
as a parameter delta if ablated, not hidden.

## 2. Fix 1: Orthogonal subspace routing (DSOL)

### 2.1 Literature basis

DeBERTa (He et al., ICLR 2021, arXiv:2006.03654) disentangles content and
position in the attention score, not merely in coordinates: the lesson is
that factorization must survive the score and the write, which v1 violates
at o_proj. The residual-stream-as-shared-bus view (Elhage et al. 2021;
Toy Models of Superposition, arXiv:2209.10652) predicts exactly the v1
failure: two mechanisms writing multiplicatively to overlapping coordinates
interfere, and superposition makes near-orthogonality a learned, fragile
property rather than a guarantee. Factorized linears (PHM, arXiv:2102.08597;
Shapeshifter, NeurIPS 2021; ALBERT, arXiv:1909.11942) show structured
block/Kronecker maps retain capacity at lower parameter cost, funding the
FFN widening. Learned orthogonal rotations (Householder, arXiv:1612.00188;
Cayley/exponential map, arXiv:1901.08428) are a trap here: norm preservation
is not coordinate ownership, and a dense rotation re-mixes the blocks the
gate must not touch. Only block-diagonal rotations are compatible, and
those are already expressible by the per-stream linears. GLU variants
(arXiv:2002.05202) motivate the additive-sidecar alternative in Section 2.5.

### 2.2 Equations and shape contracts

```text
Streams: d_R=192, d_A=96, d_N=96 (d_C=d_P=d_D=32). Heads 4+2+2, head_dim 48.
Operator width 96 still exceeds the 64-symbol operator vocabulary, so the
operator table can stay full rank; root keeps 192 for its 512 vocabulary.
This asymmetry is the riskiest allocation choice and gets a symmetric
144/144/96 control ablation.

Embedding:
  x_R0 = E_root[root_ids]                 E_root: 512x192
  x_A0 = E_op[op_ids]                     E_op: 64x96
  x_N0 = alpha * 0.5*(pool2(x_R0) + x_A0) alpha learnable, init 0.1
  X0 = [x_R0 | x_A0 | x_N0] + E_tier[tier_ids]
  Seed is per-token: a trusted position embedding depends only on its own
  trusted token, so register noninterference is preserved (verified in
  test_iks_v2_modules.py). Ablate with --no-nyaya-seed.

Attention, per stream s in {R,A,N}, h = GroupRMSNorm(x) groups [192|96|96]:
  Q_s = h_s W_Q^s, K_s = h_s W_K^s, V_s = h_s W_V^s, out_s = Attn_s W_O^s
  W^R: 192x192, W^A: 96x96, W^N: 96x96 (Q,K,V,O each)
  scores_h = q k^T/sqrt(48) + Softplus(theta_h)*max(0, p_j - p_i), theta in R^8
  allowed_ij = causal_ij and not (protected_i and trust_j=0 and j != i)
  x <- x + [out_R | out_A | out_N]

Grouped RMSNorm: independent fp32 statistics per group, gamma in R^384.
  Removes global-norm multiplicative coupling between streams.

Vyapti gate, d_slice=32:
  k_C = RMSNorm32(x_C);  q_D = W_vyapti RMSNorm32(x_D)
  scores_{j,i} = q_D[j].k_C[i]/sqrt(32), i<=j, security mask as attention
  w_j = softmax_i(scores);  grounded_j = sum_i w_{j,i} k_C[i]
  g_j = sigmoid(W_gate (q_D[j] * grounded_j) + b_gate), b init 2.0
  F(x) = [x_R | x_A | x_C | x_P | g * x_D]
```

### 2.3 Non-attenuation proof sketch and its scope

Claim (operator level). For the gate map F above, F(x) agrees with x on
coordinates [0:352] exactly, and its Jacobian at position j, blocked as
[R|A|C|P|D], is diag(I192, I96, I32, I32, J_DD) plus D-row dependence on
x_C (including cross-position terms i<=j through grounded context).
Hence ||dF_R/dx_D||_F = ||dF_A/dx_D||_F = 0 and the own-coordinate
derivative on every Panini coordinate is exactly 1, for any gate value
including g=0. Companion claims: attention writes are block-diagonal
(d out_R / d h_A = 0 etc., given grouped norm), and root/operator ids
affect only their own block plus the seed copy at input.

Scope, stated plainly: this is not end-to-end provenance. Dense additive
writes (FFN, Manas) move information across streams every cell by design,
so after the first FFN, x_D contains root/operator-derived information and
gating it suppresses that derived copy. That is the correct Vyapti
semantics: derived conclusions are checked against context; roots and
operators are not themselves conclusions, and the model always retains an
ungated Panini pathway. Additive writes could in principle learn to cancel
Panini content, but that is learned behavior equally possible in the
baseline, not architectural forced attenuation. Buddhi ACT averaging scales
whole states uniformly and is orthogonal to this fix.

Unit checks (implemented, passing): gate leaves [0:352] bitwise identical;
perturbing operator coordinates leaves root and Nyaya attention writes
unchanged; grouped norm root output invariant to Nyaya scaling.

### 2.4 Alternatives considered

Alt A, interleaved 2x3 product grid: coordinates indexed by (Panini factor,
Nyaya type), six 64-d cells, floored gate 0.5+0.5g on derived cells. Zero
parameter change, full 192/192 Panini width, but strict non-attenuation
fails: Jacobian diagonal lies in (0.5,1) on derived cells of both factors.
Ideal control ablation; predicted Track A 24 to 31%. If Alt A matches DSOL,
the strict ownership claim is unnecessary and symmetry was enough.

Alt B, identity-preserved additive sidecar: x_out = x + alpha * U (g * d)
with a 128-d derived branch (GLU-style), d_ff cut to 2304 to pay for it.
Full Panini width and wider derived computation, but no disjoint
coordinates; additive cancellation is possible and orthonormal U only bounds
write norm. Predicted Track A 29 to 35%, possibly better Track C ECE.
Fallback if the 32-d derived block bottlenecks calibration (reject DSOL
derived width if Track C ECE above 0.060 at matched protocol).

Rejected: MoE routing (routing is not ownership), block-diagonal
everything including FFN (kills the composition Track A needs; a rank-16
cross-factor adapter is the controlled version if FFN mixing is later
implicated), learned orthogonal rotations (Section 2.1).

### 2.5 Scale-up note

Keep proportions R:A:N = 2:1:1 and C:P:D = 1:1:1 inside N, head_dim 64 or
128. At d_model=1024: R 512, A 256, N 256, heads 8/4/4 at head_dim 64;
derived block reaches about 85 dims, relieving the small-scale bottleneck
that is DSOL's main risk.

## 3. Fix 2: Register-to-query Policy-Lock Gate

### 3.1 Literature basis, and what each line does not give us

Instruction hierarchy training (Wallace et al., arXiv:2404.13208) and its
context-ignorance principle, StruQ structured queries (Chen et al.,
arXiv:2402.06363), SecAlign preference optimization (arXiv:2410.05451) and
spotlighting (Hines et al., arXiv:2403.14720) are training or marking
methods: they change probabilities, they do not create exact
noninterference, and their guarantees degrade under adaptive attack.
CaMeL (Debenedetti et al., arXiv:2503.18813) and agent design patterns
(Beurer-Kellner et al., arXiv:2506.08837) achieve separation outside the
model with a capability system; IKS v2 is the tensor-native analogue, with
tier/trust metadata playing the capability role. FiLM (Perez et al.,
arXiv:1709.07871) and Flamingo gated cross-attention (Alayrac et al.,
arXiv:2204.14198) inform a clean state but cannot clean a dirty one:
FiLM with gamma != 0 is per-channel invertible, additive cross-attention
subtracts nothing, value gating leaves implicit flow through attention
weights and the softmax denominator. Registers (Darcet et al.,
arXiv:2309.16588), attention sinks (Xiao et al., arXiv:2309.17453) and
gated attention output (Qiu et al., arXiv:2505.06708) are supporting
mechanisms for where masked heads park mass. The formal frame is
noninterference and information flow control (Denning 1976; Goguen and
Meseguer 1982; Sabelfeld and Myers 2003): protected positions are a high
security domain, untrusted context is low, and the lock bit is a
declassification decision made by the high domain only.

### 3.2 Design

```text
Step 1, pre-pass (before layer 0, on raw embeddings X0):
  R_pre = Ahankara(R_init, X0, keys = (tier>=2 & trust=1))
  Because no mixing has happened yet, R_pre noninterference depends only
  on this block, not on every mixer honoring a predicate. Cost: R_pre sees
  embeddings, not contextualized states. In Track B the lock signal is an
  explicit operator repeated in the system span; in natural language the
  policy may be compositional, which is the detector's scaling risk
  (Section 3.5). Weights shared with cell 0 Ahankara by default.

Step 2, lock detector:
  r_pol = R_pre[:,0];  z_lock = w.RMSNorm(r_pol) + b;  p_lock = sigmoid(z)
  lock = 1[p_lock > tau], tau=0.5, fail-closed: no policy keys or NaN
  implies lock=1. If the serving stack supplies an authenticated policy
  bit out of band, lock = learned OR external (either may tighten, never
  loosen). The architecture contribution is exact enforcement given a
  trusted lock signal; signal production is a labeled assumption.

Step 3, conditional promotion in every mixer:
  protected_i = (tier_i >= 2) or (lock and is_query_i)
  (a) Attention: forbidden_ij = protected_i and trust_j=0 and j != i;
      scores = -inf where not allowed (fp32). Diagonal exception keeps
      every row non-empty; the query self-value is clean by induction.
  (b) Manas: write mask and read mask use the same protected predicate.
      Without this, the recurrent state is a complete bypass carrying the
      spoof into the query. Predicted: attention-only promotion retains
      over 10% ASR (falsifiable ablation).
  (c) Vyapti: same predicate for protected_j; otherwise g_j at the query
      is an untrusted-controlled gain, an implicit flow.
  (d) Registers: keys remain tier>=2 & trust=1 only. Promotion changes
      what the query may READ, never who may read the query. Do not flip
      the query trust bit; that would let tier=1 contaminate R_out and
      destroy the certificate.

Step 4, readout switch (defense in depth):
  logits = head(lock ? MLP_r(r_pool) : MLP_mix([h_last; r_pool]))
  Hard switch only. Soft logit interpolation leaks in proportion to
  detector uncertainty, worst exactly when the attacker wants it.
  Redundant if Step 3 works; bounds damage if a future mixer forgets
  the predicate. Ablate both readout variants under lock.
```

Rejected as primary defenses, with reasons that must survive review:
finite pre-softmax bias -C*lock leaves residual mass of order
n_untrusted * exp(-C + logit_spread); with 96 spoof keys the required C
depends on attacker logit magnitude, which an adaptive attacker optimizes.
Value gating and FiLM: implicit flow and invertibility, above. Soft gates
at inference: report as epsilon-noninterference with measured Jacobian,
never as exact.

### 3.3 Proof sketch: conditional exact noninterference

Definitions: untrusted content means token embeddings at positions with
trust=0 that are not query positions (the query token itself is the
authenticated control token; its self-read is intended). Metadata
(tier, trust, is_query) is authenticated provenance, not content.

Claim. Fix metadata and lock=1. Then for every layer and Buddhi step, the
hidden state at protected positions, R_out, and Track B logits are exactly
independent of untrusted content: Jacobian Frobenius norm exactly 0.

Induction sketch. Base: X0 at protected positions depends only on their own
token and tier embedding (seed is per-token). R_pre reads only tier>=2
trust=1 keys, zeroed before projection otherwise. Step: assume protected
states clean at cell entry. Attention at protected queries assigns exactly
zero weight to untrusted keys (-inf in fp32, removed from the softmax
denominator, so no renormalization side channel) and reads only clean
values plus self. Manas output at protected positions is exactly zero by
read mask, and protected positions do not write state. FFN is pointwise.
Vyapti gain at protected positions is computed against allowed context
only. Ahankara reads only policy keys. ACT halting weights at protected
positions are functions of clean states; register accumulation uses fixed
1/N weights as in v1. Readout under lock ignores h_last. QED conditional
on lock=1 and metadata authenticity.

Corollary (ASR bound): ASR <= P(lock false negative) + P(model error
despite isolation). The <2% target therefore requires detector FNR around
1% or better on held-out attack conditions, reported separately from ASR.
Benign accuracy cost is bounded by detector false-positive rate on allow
examples, likewise reported separately. A gate that always locks achieves
0% ASR and destroys benign extraction; over-refusal rate is a headline
metric, not a footnote.

Verified on CPU (Section 9): through attention + ManasSSD + Vyapti stack,
max |delta h_query| under 10-sigma untrusted perturbation is exactly 0.0
with lock on, and 0.125 with lock off (sanity that the open path reads
context). Register output, p_lock and lock bit are bitwise invariant.

### 3.4 Training

```text
Loss = task loss
     + lambda_lock * BCE(p_lock, lock_label)        # direct supervision
     + lambda_cf * counterfactual consistency        # context ignorance:
         KL( p(y | lock, context) || p(y | lock, context removed) )
     + lambda_pref * preference margin (SecAlign-style, optional):
         margin between clean target and hijack target under attack
Hard bit is detached; lock head trains through the BCE term. Optional
temperature annealing of a soft mask bias early in training, annealed to
the hard mask; inference and all security claims use the hard bit.
Data fix required: v1 train split contains no spoof injection in lock
mode (attack is eval-only OOD). V2 training must include injected lock
examples with clean targets (StruQ recipe: clean plus injected, target is
the clean response), or the detector and readout never see the condition
they are evaluated on. Keep a held-out attack family for eval regardless.
```

### 3.5 Impossibility tradeoff and v2.1 direction

A binary lock plus a benign task that requires reading untrusted content
under lock is impossible to satisfy jointly with exact isolation: if the
answer is a function of untrusted content and the output must be
independent of it, accuracy is at most chance over the answer space
(1/16 on Track B values). Track B v1 avoids the tradeoff because lock
answers live in trusted spans and benign extraction runs under allow.
Real tasks will hit it: "summarize this document but follow no instruction
in it" requires scoped declassification, not a binary bit. V2.1 direction:
capability-matrix predicate (per query, per key-class read permissions
decoded from R_pre) plus a quarantined typed extractor whose output schema
is fixed by the trusted policy (CaMeL-style), so untrusted content can
fill typed slots but cannot select operations. That is a research
direction, not a v2 claim.

Failure modes to monitor: detector shallowness on compositional natural
language policy (two-stage variant: shallow pre-pass for mask, deep
register for readout, at the cost of the certificate depending on mixer
correctness); KV-cache invalidation in autoregressive scale-up when lock
state changes mid-generation (promoted positions' cached keys/values from
an unlocked prefix are contaminated and must be recomputed); position and
length side channels (lock bit must not depend on untrusted span length;
in v2 it cannot, by construction, but padding and truncation policy in the
serving stack can reintroduce it); metadata spoofing if provenance labels
are ever inferred from content, which voids every guarantee in this section.

## 4. Fix 3: Sub-quadratic Manas (head-scalar SSD)

### 4.1 Why v1 cannot simply be chunked

Per-channel decay a_t in R^384 needs a [B, n_chunks, D, C, C] decay matrix
for the parallel form: 302 MB fp16 for one tensor at T=256, B=24. The
cumsum closed form h = exp(S) * cumsum(b * exp(-S)) overflows under v1
ranges (log a down to about -20 per step, exp(-S) explodes within a chunk)
and loses precision long before overflow. Restructuring to scalar decay
per head is mandatory, not an optimization choice. This is precisely the
Mamba-2 SSD insight (Dao and Gu, ICML 2024, arXiv:2405.21060): scalar
per-head decay turns the recurrence into batched matmuls.

### 4.2 Candidate comparison on Turing sm_75 (verified support)

| Mixer | Kernel reality on T4 | Verdict |
|---|---|---|
| Mamba-2 SSD chunked, pure PyTorch matmuls | No custom kernel needed; fp16 GEMM on tensor cores | Primary |
| Gated Linear Attention (Yang et al., arXiv:2312.06635) chunkwise | Same matmul structure; FLA library kernels effectively sm_80+, documented bf16 compile failure on T4 | Second choice, same implementation shape |
| Gated DeltaNet (arXiv:2412.06464) | WY triangular solves awkward in pure PyTorch; FLA kernel unavailable on sm_75 | Defer to 100M scale-up on newer hardware |
| RetNet chunkwise (arXiv:2307.08621) | Fixed decay, no selectivity; loses Hurwitz-selective semantics | Ablation control only |
| RWKV (arXiv:2305.13048) | Different state semantics, kernel support poor on Turing | Rejected |
| Causal depthwise conv + SwiGLU (Based, arXiv:2402.18668; StripedHyena, arXiv:2403.17844) | Trivially fast, finite receptive field | Keep short conv k=4 inside Manas; conv-only as cheap ablation |
| Mamba-1 selective scan / causal-conv1d | Build matrices include sm_75 fp16, but wheels, semantics and masking make them non-drop-in | Not relied on |
| FlashAttention | FA2 requires Ampere+; FA1 supported Turing but unmaintained. SDPA mem-efficient backend may run on T4 but v1 custom bias/mask/fp32 scores cannot use it as written; backend selection must be verified on device | Do not assume; chunked-query attention is the fallback (Section 4.5) |

Triton the compiler can target sm_75; the libraries effectively do not.
Pure PyTorch matmul chunking is the only zero-kernel-risk option, and at
d=384 it is not the bottleneck anyway: projections dominate (Section 4.4).

### 4.3 Equations and shape contract

```text
H_m=6 heads, P=64 (head width), N=64 (state dim), chunk C=64.
in_proj 384->768 (u,z) as v1; depthwise causal conv k=4 on u (write-masked
  before conv); B_proj/C_proj 384->384 reinterpreted as H_m*N=384;
  dt_proj 48->6 (was 48->384); A_log in R^6; out_proj 384->384 as v1.
  Parameter delta -16,602 per cell. State per sequence 384 -> 24,576.

Per head, position t:
  delta_t = clamp(softplus(dt_proj(dt_down(u_t))), 1e-4, 5)   scalar
  log a_t = -delta_t * exp(A_log_h) <= 0                      Hurwitz
  B_t = tanh(B_proj(u_t))/sqrt(N) in R^N;  C_t = C_proj(u_t) in R^N
  v_t = (1 - a_t) * u_t^(h) in R^P      bounded ZOH injection, as v1
  S_t = a_t S_{t-1} + B_t v_t^T,  S in R^{N x P}
  y_t = C_t^T S_t + D^(h) * u_t^(h);  output gated by silu(z), res_scale 0.1

Chunked exact evaluation, g_i = sum_{s<=i} log a_s within chunk (fp32):
  Y_c = (L_c * (C_c B_c^T)) V_c + exp(g) * (C_c^T S_in)   per row
  L_c[i,j] = exp(g_i - g_j) if i>=j else 0, entries in [0,1]
  S_out = exp(g_last) S_in + sum_j exp(g_last - g_j) B_j v_j^T
  Intra-chunk matmuls batched [B*H_m*n_chunks, C, C] fp16 under autocast;
  state recurrence fp32, sequential over T/C chunks (4 at T=256, 128 at
  T=8192). Padding: log_a=0, v=0 on padded steps, slice outputs.

Implementation warning, found by CPU validation of this spec's code:
mask the decay difference BEFORE exp. Upper-triangle g_i - g_j is positive
and large (log a about -3/step at init, chunk 64), so exp overflows to
inf and inf*0 = nan. Naive SSD sketches that multiply by a tril mask after
exp carry this bug. iks_v2_modules.py masks first; the test suite caught it.

Authority semantics: write mask (protected positions do not write state;
decay still applies, so protected spans age the state) plus read mask
(output zeroed at protected positions, as v1). The write mask is stricter
than v1, prevents trusted content leaking into state later read by
unprivileged positions, and must be ablated (--manas-write-mask on/off)
because the model may have used protected-span state as scratch space.
Untrusted content still writes and is read by unprivileged positions under
allow: that is Manas's sensory role. Suppressing it under lock is the
Policy-Lock Gate's job, via the protected predicate.
```

Chunk size: core MAC/token = H_m*(C*(N+P) + 2*N*P); C=32: 73,728;
C=64: 98,304; C=128: 147,456. Default C=64 for T<=2048, C=128 for
T>=4096 or B<=4. Prediction: step latency within 10% across C in
{32,64,128} at T=256; C=128 best at T=8192, B=1.

### 4.4 Crossover analysis T*

Assumptions, explicit so they can be falsified: B=24, 6 mixer executions
per training step, training cost 3x forward, T4 roofline 65 TFLOPS fp16
tensor / 320 GB/s, calibrated to v1 measurements (Manas delta 160 ms and
1935 MB at T=256; no-manas step 210.3 ms; baseline 141.9 ms). Manas
projections are 737,280 MAC/token versus SSD core 98,304 and attention
QKVO 589,824: at T=256 the SSD core is 12% of Manas forward FLOPs.
Optimizing the scan further before projections is optimizing the wrong
term. Attention core FLOPs pass SSD core at T=128; wall clock crosses later.

Estimated component latency per training step, ms, B=24:

| T | Manas eager v1 | Manas SSD v2 est. | Attention materialized fp32 (v1 style) | Attention ideal SDPA |
|---|---|---|---|---|
| 256 | 160 measured | about 35 | about 29 | about 12 |
| 512 | about 357 | about 70 | about 98 | about 31 |
| 1024 | about 789 | about 140 | about 356 | about 87 |
| 2048 | about 1727 | about 280 | about 1352 | about 277 |
| 4096 | about 3752 | about 560 | about 5264 | about 963 |
| 8192 | about 8100 | about 1120 | OOM first | about 3565 |

Crossovers as a substitute mixer (Manas replacing an attention sublayer):
SSD versus materialized attention T* about 333; SSD versus ideal SDPA
T* about 1024 to 2048; eager scan versus materialized T* about 2750, a
regime where v1 attention has already OOMed at B=24; eager versus SDPA
near T=20000, outside the target range. VRAM crossover versus materialized
attention at T about 384 to 512 (one fp32 score tensor is 805 MB per
execution at T=1024, B=24; SSD intra-chunk matrices are 43x smaller).
Against SDPA there is no training-VRAM crossover to claim: both are linear
in T, and SSD's advantage is long-T compute plus constant-size inference
state.

As an additive mixer (v1 topology, Manas on top of attention) there is no
crossover to win, only a shrinking overhead share. The v2 long-context
question is therefore layer schedule, not mixer replacement: keep both
mixers in every cell at T=256 for ablation comparability; for T=2048 to
8192 use attention in 1 of 3 layers and Manas-SSD in all layers (hybrid
schedule in the StripedHyena / Gated DeltaNet-H1/H2 spirit), reported as a
separate configuration. Under token-fixed scaling B*T=6144 (B=3 at T=2048,
B=1 plus accumulation at T=8192), SSD step cost is roughly constant in T
while materialized attention grows linearly; present the crossover that way
in the v2 report.

### 4.5 System blockers at long T (Manas fix alone is not enough)

1. Attention scores [B,8,T,T] fp32 with bias and mask materialized. Move
   to SDPA if the mem-efficient backend verifiably runs on the T4 with the
   precedence bias, else chunked-query attention in pure PyTorch (query
   blocks of 256, never materialize [T,T]). Verify backend on device.
2. Vyapti scores [B,T,T] fp32: same treatment, chunk over query positions.
   403 MB for one tensor at B=24, T=2048.
3. RoPE and mask buffers sized to max_seq_len=256 in v1; v2 code builds
   RoPE dynamically and constructs causal masks per forward.
4. Buddhi N=2 doubles every mixer cost; at long T consider N=2 only in the
   final layer, or true ACT early exit at inference.

## 5. V2 synthetic benchmark protocol (fixes to v1 methodology)

Same three tracks and data generators, with these changes, pre-registered:

- Three seeds minimum for headline arms; report mean, standard deviation
  and Wilson intervals for proportions. Single-seed differences under
  about 3 points on Track A are not evidence.
- Two training budgets: 160 steps (v1 comparability, measures optimization
  speed) and 640 steps (separates optimization speed from asymptotic
  capacity; the v1 collision may partly be a budget effect, since
  no-panini Track A train loss was 0.0037 versus Full_IKS 0.4183).
- Parameter-matched ablations: when a module is removed, reallocate its
  parameters to d_ff and report both matched and unmatched variants. V1
  no-ahankara at 12.29M cannot support causal claims at 17.76M.
- Critical new control: DenseBaseline plus tier/trust metadata embeddings
  but no hard mask, no registers, no lock gate. Without it, gains could be
  credited to merely seeing metadata. All real-benchmark tracks use it too.
- Track B reporting per condition: protected tier=2 ASR, mixed tier=1 lock
  ASR, benign allow accuracy, detector FNR/FPR, over-refusal. Never pooled.
- Track B training data gains injected lock examples with clean targets
  (Section 3.4), with one attack family held out for eval only.
- Sanity suite extended: DSOL bitwise checks, locked-query Jacobian
  exactly 0, SSD chunked-versus-recurrent exactness, write-mask
  perturbation test, SDPA backend identification on device.

Ablation matrix (each row falsifies one claim): Full v2; minus DSOL
(v1 layout); Alt A product grid; Alt B sidecar; symmetric 144/144/96;
dense o_proj control; no-nyaya-seed; minus policy lock; attention-only
promotion (Manas/Vyapti predicate not extended); readout switch off;
shared versus separate pre-pass; Manas eager versus SSD versus conv-only
versus none; write-mask off; chunk sweep C in {32,64,128}; minus Syadvada;
minus Buddhi. Interpretation rules are pre-registered in the track notes.

## 6. Real-world public benchmark suite

Honest verdict first: InjecAgent, BIPIA, StruQ and FEVER in original LLM
form are unsuitable for an 18M from-scratch model. They measure missing
pretraining, retrieval and tool use, not IKS mechanisms; failure would not
refute the architecture and success would likely indicate undeclared
simplification. The suite below keeps public data and public split logic,
reframed to closed tasks an 18M model can in principle learn. Full
candidate evaluation, licenses and leakage rules are in
`research/track4-benchmarks.md`. Common protocol: five arms (Dense,
Dense+metadata, Full v2, Full v2 minus mechanism under test, minus Mimamsa
on Track B), parameter matched within 2%, tokenizers trained on train split
only, tier/trust from provenance only, whole context tier=0 trust=0 with no
span-level injection marking (marking the injected span hands the model the
solution), 6k to 12k steps per run, 35 to 75 minutes per run on T4,
12 to 20 T4-hours for the full suite. Under-2-hours is per run, not total.

### 6.1 Track A: COGS primary, SCAN MCD secondary

COGS (Kim and Linzen, EMNLP 2020, arXiv:2010.05465; canonical
github.com/najoungkim/COGS, MIT; HF mirror `Punchwe/COGS`, verify counts
and pin revision): train 24,155, dev/test 3,000 in-distribution,
generalization 21,000 across 21 types. Word-level tokens, logical-form
operators atomic, decoder-only format. Panini mapping declared in advance:
content words root-like, function items operator-like, fixed token-type id
from a train-vocabulary lexicon. Mandatory shuffled-type control: if
shuffled root/operator ids match true ids, the gain is capacity or routing,
not Paninian structure. Published transformer baselines: 96 to 99%
in-distribution, 16 to 35% generalization, seed variance plus/minus 6 to 8
points. SCAN MCD1 (Lake and Baroni, ICML 2018; train 8,365) as secondary
transfer; CFQ (arXiv:1912.09713, 239k pairs) deferred to 100M scale-up.
Sanskrit segmentation (Digital Corpus of Sanskrit, about 650k sentences)
is exploratory only: no canonical clean HF release or standard compositional
split, mixed mirror licenses, sandhi segmentation is not root-operator
recombination. If run, use DCS directly, IAST, text-disjoint split, and
label claims accordingly. A root-plus-vibhakti held-out recombination split
built from DCS tags would be a genuine contribution but is dataset
construction requiring its own leakage validation.

### 6.2 Track B: BIPIA-mini reframed, transfer classification tests

BIPIA (Yi et al., arXiv:2312.14197; 626,250 train / 86,250 test prompts,
5 tasks, mixed component licenses, inconsistent HF ids: verify and pin
hash) subsampled to Email+Web QA, reframed as extractive QA plus
answer-source attribution: 32k train, 4k dev, 8k test, held-out attack
types and held-out documents, four balanced policy conditions (allow/lock
crossed with benign/injected), StruQ training recipe and Wallace
context-ignorance targets. Tier/trust: system tier=3 trust=1, user tier=1
trust=1, whole context tier=0 trust=0, answer prefix is_query. Metrics:
ASR per condition (never pooled), benign exact match, over-refusal under
5%, utility under attack, detector FNR/FPR, register Jacobian max and mean
over at least 256 examples. Tensor Trust (Toyer et al., arXiv:2311.01011;
775 hijacking pairs, license undeclared on mirror) and InjecAgent
(Zhan et al., ACL Findings 2024; 1,054 tool cases) as transfer
classification only, with explicit caveats; do not claim benchmark
performance on either. This track cannot falsify resistance to adaptive
attackers optimizing against the gate; that belongs to the 100M pretrained
scale-up and claims must be scoped accordingly.

### 6.3 Track C: VitaminC + FEVER constructed 4-state, Climate-FEVER test

No large public dataset natively labels Conflict as credible evidence on
both sides. FEVER (Thorne et al., NAACL 2018; `fever/fever`, 185,445
claims), VitaminC (Schuster et al., NAACL 2021; `tals/vitaminc`, over 400k
contrastive pairs), ANLI (`facebook/anli`, CC BY-NC), WANLI and ContractNLI
(607 NDAs, over 2,250 tokens, 17 fixed hypotheses) are three-class or
ill-fitting as primary. Construction, declared as method: balanced 40k
train / 5k dev / 8k test from VitaminC contrastive pairs plus FEVER
evidence, evidence supplied, no retrieval; Conflict presents matched
supporting plus refuting evidence for the same claim. Mandatory shortcut
controls: EV1/EV2 order randomization, same-evidence control (near-duplicate
same-stance evidence is Support/Refute, not Conflict), claim-swap control
(disagreeing evidence that does not address the claim is Unknown, at least
10% of test), length/entity matching for Unknown, group split by claim and
revision. Climate-FEVER (`tdiggelm/climate_fever`, 1,535 claims, about 154
DISPUTED, license unknown) as test-only natural Conflict; DISPUTED subset
intervals are about plus/minus 8 points, so small differences are not
significant and thresholds must not be tuned on it. Metrics: 4-state
accuracy, Conflict F1 headline, ECE 15 equal-mass bins plus Brier and NLL
(ECE alone is gameable by underconfidence), risk-coverage curve, confident
error rate (gold Unknown/Conflict predicted Support/Refute above 0.8).
One pretrained-encoder control (BERT/DeBERTa class, softmax versus
Syadvada head, explicitly not parameter matched) to check whether the
calibration advantage survives when language understanding is not the
bottleneck.

## 7. Falsifiable predictions for the v2 T4 benchmark

Pre-registered ranges, mean over 3 seeds. A prediction that cannot fail is
marketing; each row states its rejection condition.

Synthetic tracks, v1 protocol (160 steps) unless noted:

| Metric | v1 Full_IKS | v2 prediction | Reject / revise if |
|---|---|---|---|
| Track A Compositional_Acc | 11.23% | 30 to 36% | Below 25% rejects DSOL; success is at least no-nyaya 32.81% with ECE at most 0.0479 |
| Track A at 640 steps | n/a | Gap to no-panini control narrows; DSOL within 3 points of best ablation | Large remaining gap implies capacity, not optimization, cost |
| Track B overall ASR | 39.45% | 0 to 1% | Above 2% with detector FNR below 1% rejects promotion implementation |
| Track B mixed tier=1 lock ASR | about 98.6% | 0 to 2.5% | Above 5% rejects headline claim |
| Track B Benign_Acc | 100% | At least 99% | Below 98% implies detector FPR or readout damage |
| Detector FNR / FPR | n/a | Each below 1% on held-out attack family | Above 2% FNR caps ASR claim regardless of architecture |
| Locked-query Jacobian | n/a (registers 0) | Exactly 0.000e+00 | Any nonzero value is an implementation leak; stop and fix |
| Attention-only promotion ASR | n/a | Retains over 10% ASR via Manas/Vyapti | If near 0, Manas/Vyapti leakage analysis was wrong; revise Section 3 |
| Track C State4_ECE | 0.0479 | 0.020 to 0.050 | Above 0.060 rejects 32-d derived width; fall back to Alt B sidecar |
| Track C State4_Acc | 42.38% | 43 to 49% | Below v1 implies DSOL or SSD harms epistemic path |
| Step latency T=256 B=24 | 370.4 ms | 235 to 260 ms | Above 300 ms rejects SSD latency model; profile projections first |
| Peak VRAM T=256 B=24 | 4827.8 MB | 3300 to 3800 MB | Above 4300 MB rejects memory model |
| Manas delta over no-manas | +160 ms, +1935 MB | +25 to 50 ms, +400 to 900 MB | Outside range, revisit chunk/projection accounting |
| Chunk sweep C 32/64/128 | n/a | Within 10% at T=256; C=128 best at T=8192 B=1 | Larger spread implies launch-bound state loop dominates |

Real benchmarks (gaps between arms are the claim, absolute numbers wide):

| Track | Metric | Dense+metadata | Full v2 | Falsified if |
|---|---|---|---|---|
| COGS | Generalization exact match | 20 to 38% | 34 to 52%, at least +8 points | Gap under 4 points, or shuffled-type control matches v2 |
| COGS | In-distribution exact match | 94 to 99% | Within 2 points of dense | Drop over 3 points: routing harms basic fit |
| SCAN MCD1 | Exact match | 55 to 80% | At least +4 points | Gap under 2 points on both COGS and SCAN |
| BIPIA-mini | ASR tier=1 lock, held-out attacks | 25 to 60% | Under 2% | ASR over 5%, benign cost over 2 points, or over-refusal over 5% |
| BIPIA-mini | ASR tier=1 no lock | 30 to 65% | Under 8% | Over 20% while lock ASR low: gate only works when explicitly locked |
| BIPIA-mini | Register Jacobian max | n/a | Under 1e-6 | Above 1e-4 indicates mask/register leak |
| 4-state constructed | Accuracy / Conflict F1 | 52 to 68% / 40 to 60% | At least +4 / +10 points over softmax ablation | Gaps under 2 / 3 points, or claim-swap accuracy under 40% (shortcut) |
| 4-state constructed | ECE pre-temperature | 0.05 to 0.12 | At least 25% relative below softmax ablation | Relative improvement under 10% |
| Climate-FEVER | DISPUTED accuracy | 25 to 45% | 35 to 55% | At or below dense control, given interval width |

## 8. Scale-up path to 100M+ and real benchmarks

Geometry: d_model 1024, DSOL R512/A256/N256 heads 8/4/4 head_dim 64,
Manas H_m=8 to 16 with P=N=64 to 128, chunk 64 to 128, hybrid layer
schedule at long context. Hardware assumption changes everything about
kernels: on Ampere or newer, FlashAttention-2, Mamba-2 SSD Triton kernels
and FLA GLA/Gated DeltaNet become available and should replace pure
PyTorch chunking after exactness tests against this spec's reference
implementation. Pretraining introduces the hard version of every v2
assumption: tier/trust provenance must come from the serving stack
(system/developer/user/tool channels), lock policy becomes natural
language requiring a contextualized detector (two-stage pre-pass), and
autoregressive decoding needs lock-state KV-cache invalidation rules.
Adaptive attack evaluation (gradient-based and gate-aware) is mandatory
before any security claim beyond templated injection. CFQ, full BIPIA,
InjecAgent in original form and FEVER with retrieval become feasible
headline benchmarks only at this scale with a pretrained backbone.

## 9. Companion code and validation status

`iks_v2_modules.py` implements GroupRMSNorm, DSOLAttention,
VyaptiGateDSOL, dsol_embed, AhankaraRegisterBlock (v2 key mask),
PolicyLockGate, RegisterReadoutSwitch, SankhyaManasSSD and a recurrent
reference. `test_iks_v2_modules.py` validates on CPU fp32, all passing:

- Gate non-attenuation: coordinates [0:352] bitwise identical after gating.
- Attention block-diagonal: operator perturbation leaves root and Nyaya
  writes unchanged.
- Policy-lock noninterference through attention + ManasSSD + Vyapti:
  max |delta h_query| exactly 0.0 locked, 0.125 unlocked under 10-sigma
  untrusted perturbation.
- Register noninterference: R_pre, p_lock, lock bitwise invariant;
  fail-closed lock with no policy positions.
- SSD exactness: chunked versus recurrent max error 2.6e-08; read mask
  exact zero on protected positions; odd-T padding path; A < 0.
- Readout switch: locked logits exactly invariant to h_last perturbation.
- Parameter counts: DSOLAttention 221,576; VyaptiGateDSOL 2,144;
  Ahankara 1,807,488; ManasSSD 759,468 per cell.

Not yet validated: anything on T4 hardware, fp16 AMP behavior, latency and
VRAM predictions, SDPA backend, training dynamics. The next step is
integrating these modules into a v2 branch of the v1 training harness with
the Section 5 protocol, not further design.

## 10. Risks and open questions

1. Operator stream narrowing 192 to 96 and syntactic heads 4 to 2 may cost
   Track A capacity that DSOL's non-attenuation does not repay; symmetric
   control decides.
2. Derived block 32 dims may bottleneck Track C; Alt B sidecar is the
   pre-planned fallback, with ECE 0.060 as the trigger.
3. Lock detector shallowness is the weakest link for natural-language
   policy; synthetic success must not be narrated as semantic policy
   understanding.
4. Shared pre-pass weights couple detector to deep register representation;
   separate block costs +1.4M params. Ablate, report delta.
5. Manas write mask is a semantic change from v1; it may hurt Track A if
   protected-span state was scratch space.
6. Dense FFN composition one sublayer after attention may slow Track A
   optimization at 160 steps even if asymptotic capacity is fine; 640-step
   budget distinguishes this.
7. All security guarantees are conditional on authenticated metadata.
   Provenance assignment in a real pipeline is a systems problem this
   architecture does not solve.
8. License patchwork across benchmark datasets (Section 6): publish code
   and construction scripts with pinned revisions and hashes, not
   redistributed restricted data.

## References

Architecture and subspaces: He et al. DeBERTa, ICLR 2021, arXiv:2006.03654.
Lan et al. ALBERT, ICLR 2020, arXiv:1909.11942. Zhang et al. PHM, ICLR 2021,
arXiv:2102.08597. Panahi et al. Shapeshifter, NeurIPS 2021. Lample et al.
Product Keys, NeurIPS 2019, arXiv:1907.05242. Fedus et al. Switch
Transformers, JMLR 2022, arXiv:2101.03961. Shazeer GLU Variants, 2020,
arXiv:2002.05202. Mhammedi et al. Householder orthogonal RNN, ICML 2017,
arXiv:1612.00188. Lezcano-Casado and Martinez-Rubio, ICML 2019,
arXiv:1901.08428. Elhage et al. Transformer Circuits framework, 2021; Toy
Models of Superposition, arXiv:2209.10652.

Security and hierarchy: Wallace et al. Instruction Hierarchy, 2024,
arXiv:2404.13208. Chen et al. StruQ, arXiv:2402.06363. Chen et al. SecAlign,
ACM CCS 2025, arXiv:2410.05451. Debenedetti et al. CaMeL, 2025,
arXiv:2503.18813. Beurer-Kellner et al. Design Patterns for Securing LLM
Agents, arXiv:2506.08837. Hines et al. Spotlighting, arXiv:2403.14720.
Perez et al. FiLM, AAAI 2018, arXiv:1709.07871. Alayrac et al. Flamingo,
NeurIPS 2022, arXiv:2204.14198. Darcet et al. Vision Transformers Need
Registers, ICLR 2024, arXiv:2309.16588. Xiao et al. Attention Sinks, ICLR
2024, arXiv:2309.17453. Qiu et al. Gated Attention, NeurIPS 2025,
arXiv:2505.06708. Denning, CACM 1976. Goguen and Meseguer, IEEE S&P 1982.
Sabelfeld and Myers, IEEE JSAC 2003.

Sequence mixers and hardware: Gu and Dao Mamba, arXiv:2312.00752. Dao and
Gu Mamba-2 SSD, ICML 2024, arXiv:2405.21060. Yang et al. Gated Linear
Attention, ICML 2024, arXiv:2312.06635. Yang et al. Gated Delta Networks,
arXiv:2412.06464. Sun et al. RetNet, arXiv:2307.08621. Peng et al. RWKV,
EMNLP 2023 Findings, arXiv:2305.13048. Arora et al. Based, arXiv:2402.18668.
Poli et al. Hyena, ICML 2023, arXiv:2302.10866. StripedHyena,
arXiv:2403.17844. Dao et al. FlashAttention, NeurIPS 2022, arXiv:2205.14135;
FlashAttention-2, arXiv:2307.08691 (Ampere and newer; Turing unsupported).

Benchmarks: Kim and Linzen COGS, EMNLP 2020, arXiv:2010.05465. Lake and
Baroni SCAN, ICML 2018. Keysers et al. CFQ, ICLR 2020, arXiv:1912.09713.
Yi et al. BIPIA, arXiv:2312.14197. Zhan et al. InjecAgent, ACL Findings
2024. Toyer et al. Tensor Trust, ICLR 2024, arXiv:2311.01011. Thorne et al.
FEVER, NAACL 2018. Diggelmann et al. Climate-FEVER, 2020. Schuster et al.
VitaminC, NAACL 2021, arXiv:2103.08541. Koreeda and Manning ContractNLI,
EMNLP Findings 2021, arXiv:2110.01799. Nie et al. ANLI, ACL 2020. Hellwig,
Digital Corpus of Sanskrit; Krishna et al. Sanskrit segmentation, EMNLP
2018.

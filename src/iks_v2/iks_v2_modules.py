"""
IKS-Transformer v2 drop-in modules.

Three fixes, designed to slot into the v1 codebase
(github.com/mrutunjay-kinagi/iks-transformer-t4, model_iks.py):

1. DSOL (Disjoint-Stream Orthogonal Layout)
   Residual stream partitioned once, globally, into single-owner blocks
     x = [x_R root 192 | x_A operator 96 | x_C ctx 32 | x_P par 32 | x_D der 32]
   Block-diagonal Q/K/V/O over [R|A|N], grouped RMSNorm, and the Vyapti gate
   multiplies only the owned derived block x_D. Panini coordinates are
   bitwise untouched by the gate (exact non-attenuation).

2. Policy-Lock Gate (early policy register + conditional promotion)
   One Ahankara block runs on raw embeddings before layer 0 (weights shared
   with the first cell by default, so parameter cost is one lock head).
   A hard, fail-closed lock bit decoded from register 0 promotes query
   positions to "protected" in every mixer:
     protected_i = (tier_i >= 2) or (lock and is_query_i)
   Note the v2 predicate drops v1's blanket "or trust > 0" clause: a
   legitimate tier=1 trust=1 user query must be allowed to read context
   when no lock is active. Registers correspondingly read only
   tier>=2 & trust=1 positions, never query positions, so R_out cannot be
   contaminated through a trusted-but-context-reading user span.
   Promotion changes what the query may READ, never who may read the query:
   the query trust bit is not flipped.

3. SankhyaManasSSD (head-scalar chunked SSD, pure PyTorch, sm_75-safe)
   Replaces the eager Hillis-Steele scan. Scalar Hurwitz decay per head
   (H_m=6, P=64, N=64, chunk C=64) makes the intra-chunk form a batched
   fp16 matmul; inter-chunk state recurrence is fp32 and sequential only
   over T/C chunks. Exact versus the recurrent form up to fp reassociation
   (see recurrent_reference and the test file). Write mask + read mask for
   authority isolation.

All sensitive reductions (exp, cumsum of log-decay, softmax, sigmoid gate)
are float32, matching v1 T4 guardrails. No bf16, no custom kernels, no
FlashAttention dependency (FA2 does not support Turing sm_75).
"""

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------
# Shared primitives
# --------------------------------------------------------------------------

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        norm = x_f * torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (norm * self.weight.float()).to(x.dtype)


class GroupRMSNorm(nn.Module):
    """RMSNorm with independent statistics per stream group.

    Removes the multiplicative coupling a global RMSNorm creates between
    streams (root scale becoming a function of derived magnitude).
    Same parameter count as RMSNorm(d_model).
    """

    def __init__(self, groups=(192, 96, 96), eps: float = 1e-6):
        super().__init__()
        self.groups = tuple(groups)
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(sum(self.groups)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        parts = torch.split(x.float(), self.groups, dim=-1)
        gammas = torch.split(self.weight.float(), self.groups, dim=-1)
        out = []
        for p, g in zip(parts, gammas):
            norm = p * torch.rsqrt(p.pow(2).mean(dim=-1, keepdim=True) + self.eps)
            out.append(norm * g)
        return torch.cat(out, dim=-1).to(x.dtype)


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, max_seq_len: int = 8192, base: float = 10000.0):
        super().__init__()
        self.head_dim = head_dim
        self.base = base
        self.max_seq_len = max_seq_len
        self._build(max_seq_len)

    def _build(self, seq_len: int):
        inv_freq = 1.0 / (self.base ** (torch.arange(0, self.head_dim, 2).float() / self.head_dim))
        t = torch.arange(seq_len).float()
        freqs = torch.outer(t, inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        self.register_buffer("cos_cached", emb.cos()[None, None], persistent=False)
        self.register_buffer("sin_cached", emb.sin()[None, None], persistent=False)

    def forward(self, seq_len: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if seq_len > self.cos_cached.shape[2]:
            self._build(seq_len)  # long-context runs are not capped at 256
        return self.cos_cached[:, :, :seq_len], self.sin_cached[:, :, :seq_len]


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    d = x.shape[-1]
    x1, x2 = x[..., : d // 2], x[..., d // 2:]
    rot = torch.cat([-x2, x1], dim=-1)
    return (x.float() * cos + rot.float() * sin).to(x.dtype)


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0):
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(self.drop(F.silu(self.w_gate(x)) * self.w_up(x)))


def protected_predicate(
    tier_ids: torch.Tensor,
    lock: Optional[torch.Tensor] = None,
    is_query: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """v2 protected predicate: [B, T] bool.

    protected_i = (tier_i >= 2) or (lock_b and is_query_i)

    lock: [B] bool hard bit (or None). is_query: [B, T] bool authenticated
    query/control marker; defaults to tier == 1 positions.
    """
    protected = tier_ids >= 2
    if lock is not None:
        if is_query is None:
            is_query = tier_ids == 1
        protected = protected | (lock.unsqueeze(1) & is_query)
    return protected


# --------------------------------------------------------------------------
# Fix 1: DSOL attention + Vyapti gate
# Layout: [R 192 | A 96 | C 32 | P 32 | D 32], heads 4 + 2 + 2, head_dim 48
# --------------------------------------------------------------------------

STREAMS = (192, 96, 96)          # R, A, N widths
NYAYA_SLICES = (32, 32, 32)      # C, P, D inside N
HEAD_DIM = 48


class DSOLAttention(nn.Module):
    """Panini + epistemic attention with block-diagonal Q/K/V/O.

    Stream s in {R, A, N} reads and writes only its own coordinates.
    Mimamsa precedence bias and the hard security mask are shared across
    streams; the mask uses the v2 protected predicate and keeps the
    diagonal allowed so no row is ever all -inf.
    """

    def __init__(self, max_seq_len: int = 8192, dropout: float = 0.05,
                 use_mimamsa: bool = True):
        super().__init__()
        self.use_mimamsa = use_mimamsa
        self.norm = GroupRMSNorm(STREAMS)
        self.rope = RotaryEmbedding(HEAD_DIM, max_seq_len)
        self.q = nn.ModuleList([nn.Linear(w, w, bias=False) for w in STREAMS])
        self.k = nn.ModuleList([nn.Linear(w, w, bias=False) for w in STREAMS])
        self.v = nn.ModuleList([nn.Linear(w, w, bias=False) for w in STREAMS])
        self.o = nn.ModuleList([nn.Linear(w, w, bias=False) for w in STREAMS])
        self.heads = tuple(w // HEAD_DIM for w in STREAMS)   # (4, 2, 2)
        self.n_heads = sum(self.heads)                        # 8
        self.attn_drop = nn.Dropout(dropout)
        if use_mimamsa:
            self.mimamsa_theta = nn.Parameter(torch.full((self.n_heads,), -1.5))

    def forward(self, x, tier_ids, trust_mask, protected=None):
        # x: [B, T, 384]; tier_ids/trust_mask: [B, T]; protected: [B, T] bool
        B, T, _ = x.shape
        if protected is None:
            protected = protected_predicate(tier_ids)
        h = self.norm(x)
        h_streams = torch.split(h, STREAMS, dim=-1)

        qs, ks, vs = [], [], []
        for s, hs in enumerate(h_streams):
            H = self.heads[s]
            qs.append(self.q[s](hs).view(B, T, H, HEAD_DIM).transpose(1, 2))
            ks.append(self.k[s](hs).view(B, T, H, HEAD_DIM).transpose(1, 2))
            vs.append(self.v[s](hs).view(B, T, H, HEAD_DIM).transpose(1, 2))
        q = torch.cat(qs, dim=1)   # [B, 8, T, 48]
        k = torch.cat(ks, dim=1)
        v = torch.cat(vs, dim=1)

        cos, sin = self.rope(T)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) / math.sqrt(HEAD_DIM)

        causal = torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device))
        allowed = causal.unsqueeze(0).unsqueeze(0).expand(B, 1, T, T).clone()
        if self.use_mimamsa:
            p_i = tier_ids.float().unsqueeze(1).unsqueeze(-1)   # [B,1,T,1]
            p_j = tier_ids.float().unsqueeze(1).unsqueeze(-2)   # [B,1,1,T]
            prec = torch.clamp(p_j - p_i, min=0.0)
            scale = F.softplus(self.mimamsa_theta.float()).view(1, self.n_heads, 1, 1)
            scores = scores + scale * prec
            forbidden = (protected.unsqueeze(1).unsqueeze(-1)
                         & (trust_mask == 0).unsqueeze(1).unsqueeze(-2))
            diag = torch.eye(T, dtype=torch.bool, device=x.device)
            forbidden = forbidden & ~diag.view(1, 1, T, T)  # self always allowed
            allowed = allowed & ~forbidden

        scores = scores.masked_fill(~allowed, float("-inf"))
        attn = torch.softmax(scores, dim=-1)
        attn = torch.nan_to_num(attn, nan=0.0)
        attn = self.attn_drop(attn)
        out = torch.matmul(attn, v.float()).to(x.dtype)     # [B, 8, T, 48]

        # Block-diagonal output write: stream s output -> stream s coordinates
        outs, start = [], 0
        for s, w in enumerate(STREAMS):
            H = self.heads[s]
            o_s = out[:, start:start + H].transpose(1, 2).contiguous().view(B, T, w)
            outs.append(self.o[s](o_s))
            start += H
        return torch.cat(outs, dim=-1)


class VyaptiGateDSOL(nn.Module):
    """Causal bilinear Vyapti gate acting only on owned derived coordinates.

    F(x) = [x_R | x_A | x_C | x_P | g * x_D],  g in (0,1)^32.
    Jacobian is block diag(I_192, I_96, I_32, I_32, J_DD) with D-row
    dependence on x_C only. No gate value attenuates Panini coordinates.
    """

    def __init__(self, gate_floor: float = 0.0):
        super().__init__()
        self.gate_floor = gate_floor  # ablation only; primary uses 0.0
        d = NYAYA_SLICES[0]
        self.norm_ctx = RMSNorm(d)
        self.norm_der = RMSNorm(d)
        self.W_vyapti = nn.Linear(d, d, bias=False)
        self.gate_proj = nn.Linear(d, d, bias=True)
        nn.init.constant_(self.gate_proj.bias, 2.0)  # gate starts ~0.88 open

    def forward(self, x, tier_ids, trust_mask, protected=None):
        B, T, _ = x.shape
        if protected is None:
            protected = protected_predicate(tier_ids)
        x_r, x_a, x_c, x_p, x_d = torch.split(x, (192, 96, 32, 32, 32), dim=-1)

        k_ctx = self.norm_ctx(x_c)
        q_der = self.W_vyapti(self.norm_der(x_d))
        scores = torch.matmul(q_der.float(), k_ctx.float().transpose(-2, -1)) / math.sqrt(32)

        causal = torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device))
        allowed = causal.unsqueeze(0).expand(B, T, T).clone()
        forbidden = protected.unsqueeze(-1) & (trust_mask == 0).unsqueeze(-2)
        diag = torch.eye(T, dtype=torch.bool, device=x.device)
        forbidden = forbidden & ~diag.unsqueeze(0)
        allowed = allowed & ~forbidden

        scores = scores.masked_fill(~allowed, float("-inf"))
        weights = torch.nan_to_num(torch.softmax(scores, dim=-1), nan=0.0)
        grounded = torch.matmul(weights, k_ctx.float())
        compat = (q_der.float() * grounded).to(x.dtype)
        g = torch.sigmoid(self.gate_proj(compat).float())
        if self.gate_floor > 0:
            g = self.gate_floor + (1.0 - self.gate_floor) * g
        x_d_gated = (x_d.float() * g).to(x.dtype)
        return torch.cat([x_r, x_a, x_c, x_p, x_d_gated], dim=-1)


def dsol_embed(root_emb, op_emb, tier_emb, root_ids, op_ids, tier_ids,
               alpha_seed: torch.Tensor, use_seed: bool = True):
    """x0 = [E_root(192) | E_op(96) | alpha * S([x_R; x_A])] + E_tier.

    S is a fixed parameter-free seed: 0.5 * (pairwise-mean pool of x_R, x_A)
    tiled to the 96-wide Nyaya stream. Per-token only, so a trusted
    position's embedding remains a function of its own trusted token.
    The gate later attenuates this copy, never the Panini original.
    """
    x_r = root_emb(root_ids)                       # [B, T, 192]
    x_a = op_emb(op_ids)                           # [B, T, 96]
    if use_seed:
        pooled = x_r.view(*x_r.shape[:-1], 96, 2).mean(dim=-1)
        x_n = alpha_seed * 0.5 * (pooled + x_a)
    else:
        x_n = torch.zeros_like(x_a)
    x = torch.cat([x_r, x_a, x_n], dim=-1)
    return x + tier_emb(tier_ids)


# --------------------------------------------------------------------------
# Fix 2: Ahankara registers + Policy-Lock Gate
# --------------------------------------------------------------------------

class AhankaraRegisterBlock(nn.Module):
    """Registers cross-attend ONLY to policy positions (tier>=2, trust=1).

    v2 change from v1: key mask is (tier>=2 & trust=1), not trust=1 alone,
    and query positions are never register keys. Untrusted positions are
    zeroed before projection, so d(R_out)/d(X_untrusted) is exactly 0.
    """

    def __init__(self, d_model: int = 384, n_heads: int = 8, d_ff: int = 1056,
                 dropout: float = 0.0):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm_r = RMSNorm(d_model)
        self.norm_x = RMSNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.norm_ff = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, d_ff, dropout=dropout)

    def forward(self, r, x, tier_ids, trust_mask):
        # r: [B, R_num, D]; x: [B, T, D]
        B, R_num, D = r.shape
        T = x.shape[1]
        key_ok = (tier_ids >= 2) & (trust_mask > 0)          # [B, T]
        x_masked = x * key_ok.unsqueeze(-1).to(x.dtype)
        r_norm = self.norm_r(r)
        x_norm = self.norm_x(x_masked) * key_ok.unsqueeze(-1).to(x.dtype)

        q = self.q_proj(r_norm).view(B, R_num, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x_norm).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x_norm).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) / math.sqrt(self.head_dim)
        scores = scores.masked_fill(~key_ok.unsqueeze(1).unsqueeze(2), float("-inf"))
        has_key = key_ok.any(dim=-1).view(B, 1, 1, 1)
        attn = torch.nan_to_num(torch.softmax(scores, dim=-1), nan=0.0) * has_key.float()
        out = torch.matmul(attn, v.float()).to(r.dtype)
        out = out.transpose(1, 2).contiguous().view(B, R_num, D)
        r = r + self.o_proj(out)
        r = r + self.ffn(self.norm_ff(r))
        return r


class PolicyLockGate(nn.Module):
    """Early policy register pre-pass + hard fail-closed lock bit.

    Run BEFORE layer 0 on raw embeddings X0, so the lock certificate
    depends only on this block, not on every mixer honoring a predicate.
    Pass the first Buddhi cell's Ahankara block as `shared_block` to keep
    parameter cost at one lock head (385 params); pass None for a separate
    lightweight block (ablation, about +1.4M params at d_ff=512).

    Returns (R_pre, p_lock, lock):
      R_pre  [B, R_num, D]  certified untrusted-independent
      p_lock [B]            sigmoid logit, train with BCE aux loss
      lock   [B] bool       hard bit, fail-closed (no policy keys -> lock)

    Security claim is conditional: GIVEN lock=1, promoted query states and
    logits are exactly untrusted-independent (hard mask in every mixer).
    Detector false-negative rate is therefore the security metric and must
    be reported separately. If the serving stack supplies an authenticated
    policy bit out of band, OR it with this bit (either may tighten, never
    loosen).
    """

    def __init__(self, d_model: int = 384, r_num: int = 8, tau: float = 0.5,
                 shared_block: Optional[AhankaraRegisterBlock] = None):
        super().__init__()
        self.tau = tau
        self.block = shared_block if shared_block is not None else \
            AhankaraRegisterBlock(d_model, 8, 512)
        self.registers = nn.Parameter(torch.randn(1, r_num, d_model) * 0.02)
        self.lock_norm = RMSNorm(d_model)
        self.lock_head = nn.Linear(d_model, 1)

    def forward(self, x0, tier_ids, trust_mask, external_lock=None,
                require_policy: bool = True):
        B = x0.shape[0]
        r_init = self.registers.expand(B, -1, -1)
        r_pre = self.block(r_init, x0, tier_ids, trust_mask)
        z = self.lock_head(self.lock_norm(r_pre[:, 0])).squeeze(-1).float()
        p_lock = torch.sigmoid(z)
        has_policy = ((tier_ids >= 2) & (trust_mask > 0)).any(dim=-1)
        if require_policy:
            lock = (p_lock > self.tau) | (~has_policy) | torch.isnan(p_lock)
        else:
            lock = has_policy & ((p_lock > self.tau) | torch.isnan(p_lock))
        if external_lock is not None:
            lock = lock | external_lock.bool()
        return r_pre, p_lock, lock.detach()


class RegisterReadoutSwitch(nn.Module):
    """Defense-in-depth readout: under lock, answer from registers only.

    logits = head( lock ? MLP_r(r_pool) : MLP_mix([h_last; r_pool]) )
    Hard switch, never soft interpolation (soft leaks in proportion to
    detector uncertainty). Redundant if mixer promotion works; bounds
    damage if a future mixer forgets the protected predicate.
    """

    def __init__(self, d_model: int = 384, num_classes: int = 16):
        super().__init__()
        self.mlp_r = nn.Sequential(nn.Linear(d_model, d_model), nn.SiLU())
        self.mlp_mix = nn.Sequential(nn.Linear(2 * d_model, d_model), nn.SiLU())
        self.head = nn.Linear(d_model, num_classes)

    def forward(self, h_last, r_out, lock):
        r_pool = r_out.mean(dim=1)
        h_trusted = self.mlp_r(r_pool)
        h_mixed = self.mlp_mix(torch.cat([h_last, r_pool], dim=-1))
        h_read = torch.where(lock.unsqueeze(-1), h_trusted, h_mixed)
        return self.head(h_read).float()


# --------------------------------------------------------------------------
# Fix 3: Sankhya Manas as head-scalar chunked SSD (pure PyTorch)
# --------------------------------------------------------------------------

class SankhyaManasSSD(nn.Module):
    """Hurwitz-stable selective SSM, Mamba-2 SSD chunked form.

    Per head h (scalar decay, the change that makes tensor cores usable):
      log a_t = -delta_t * exp(A_log_h) <= 0,   a_t in (0, 1)
      S_t = a_t S_{t-1} + B_t v_t^T,  S in R^{N x P}
      y_t = C_t^T S_t + D * u_t,      v_t = (1 - a_t) u_t^{(h)}
    Chunked evaluation is exact versus recurrence (fp reassociation only):
      Y_c = (L_c * (C_c B_c^T)) V_c + exp(g) * (C_c^T S_in)
      L_c[i,j] = exp(g_i - g_j) for i>=j, g = cumsum(log a) within chunk.

    Authority isolation: write mask (protected positions do not write into
    state; decay still applies) plus read mask (output zeroed at protected
    positions). The write mask is stricter than v1 and must be ablated.
    """

    def __init__(self, d_model: int = 384, d_inner: int = 384, dt_rank: int = 48,
                 n_heads: int = 6, d_state: int = 64, chunk: int = 64,
                 d_conv: int = 4, write_mask: bool = True):
        super().__init__()
        assert d_inner % n_heads == 0
        self.H, self.P, self.N, self.C = n_heads, d_inner // n_heads, d_state, chunk
        self.d_conv = d_conv
        self.write_mask = write_mask
        self.norm = GroupRMSNorm(STREAMS) if d_model == 384 else RMSNorm(d_model)
        self.in_proj = nn.Linear(d_model, d_inner * 2, bias=False)
        self.conv = nn.Conv1d(d_inner, d_inner, d_conv, groups=d_inner, bias=True)
        self.dt_down = nn.Linear(d_inner, dt_rank, bias=False)
        self.dt_proj = nn.Linear(dt_rank, n_heads, bias=True)
        # Same shapes as v1 B_proj/C_proj (384x384), reinterpreted H*N = 384
        self.B_proj = nn.Linear(d_inner, n_heads * d_state, bias=False)
        self.C_proj = nn.Linear(d_inner, n_heads * d_state, bias=False)
        a_init = torch.exp(torch.linspace(math.log(0.05), math.log(4.0), n_heads))
        self.A_log = nn.Parameter(torch.log(a_init))   # A = -exp(A_log) < 0
        self.D = nn.Parameter(torch.ones(d_inner))
        self.h_norm = RMSNorm(d_inner)
        self.out_proj = nn.Linear(d_inner, d_model, bias=False)
        self.res_scale = nn.Parameter(torch.full((d_model,), 0.1))
        self.register_buffer(
            "tril_mask",
            torch.tril(torch.ones(chunk, chunk, dtype=torch.bool)),
            persistent=False,
        )

    def _project(self, x, protected):
        Bsz, T, _ = x.shape
        allow = (~protected).unsqueeze(-1).to(x.dtype)     # [B,T,1]
        u, z = self.in_proj(self.norm(x)).chunk(2, dim=-1)
        u = F.silu(u)
        if self.write_mask:
            u = u * allow                                  # no protected writes
        u = F.silu(self.conv(F.pad(u.transpose(1, 2), (self.d_conv - 1, 0))).transpose(1, 2))
        delta = F.softplus(self.dt_proj(self.dt_down(u)).float()).clamp(1e-4, 5.0)
        log_a = -delta * torch.exp(self.A_log.float())     # [B,T,H] <= 0, fp32
        a = torch.exp(log_a)
        Bm = torch.tanh(self.B_proj(u).float()).view(Bsz, T, self.H, self.N) / math.sqrt(self.N)
        Cm = self.C_proj(u).float().view(Bsz, T, self.H, self.N)
        v = (1.0 - a).unsqueeze(-1) * u.float().view(Bsz, T, self.H, self.P)
        if self.write_mask:
            v = v * allow.unsqueeze(-1)
        return u, z, log_a, Bm, Cm, v, allow

    def forward(self, x, tier_ids, trust_mask, protected=None):
        Bsz, T, _ = x.shape
        H, P, N, C = self.H, self.P, self.N, self.C
        if protected is None:
            protected = protected_predicate(tier_ids)
        u, z, log_a, Bm, Cm, v, allow = self._project(x, protected)

        # Pad to chunk multiple: padded steps have log_a=0 (no decay),
        # v=0 (no write), and are sliced off at the end.
        pad = (C - T % C) % C
        if pad:
            log_a = F.pad(log_a, (0, 0, 0, pad))
            Bm = F.pad(Bm, (0, 0, 0, 0, 0, pad))
            Cm = F.pad(Cm, (0, 0, 0, 0, 0, pad))
            v = F.pad(v, (0, 0, 0, 0, 0, pad))
        Tp = T + pad
        nc = Tp // C
        M = Bsz * nc * H

        # [B, Tp, H, X] -> [B, nc, H, C, X] (contiguous for batched bmm)
        Bc = Bm.view(Bsz, nc, C, H, N).transpose(2, 3).contiguous()
        Cc = Cm.view(Bsz, nc, C, H, N).transpose(2, 3).contiguous()
        vc = v.view(Bsz, nc, C, H, P).transpose(2, 3).contiguous()
        g = log_a.view(Bsz, nc, C, H).transpose(2, 3).contiguous().cumsum(dim=-1)  # [B,nc,H,C] fp32

        # Mask BEFORE exp: upper-triangle g_i - g_j is positive and large
        # (log_a ~ -3/step, chunk 64), so exp() overflows to inf and
        # inf * 0 = nan. This bug is present in naive SSD sketches.
        diff = g.unsqueeze(-1) - g.unsqueeze(-2)                           # [B,nc,H,C,C]
        L = torch.exp(diff.masked_fill(~self.tril_mask, float("-inf")))

        # Intra-chunk matmuls via contiguous batched bmm (fp16 under autocast on T4)
        Bc_m = Bc.reshape(M, C, N)
        Cc_m = Cc.reshape(M, C, N)
        vc_m = vc.reshape(M, C, P)
        L_m = L.reshape(M, C, C)
        CB = torch.bmm(Cc_m.to(x.dtype), Bc_m.to(x.dtype).transpose(1, 2))
        Y_intra = torch.bmm(L_m.to(x.dtype) * CB, vc_m.to(x.dtype))

        # Inter-chunk state recurrence strictly in fp32 (batched bmm + sequential state only)
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            w = torch.exp(g[..., -1:] - g)                                 # [B,nc,H,C]
            Bw_m = (Bc * w.unsqueeze(-1)).reshape(M, C, N)
            dS_all = torch.bmm(Bw_m.transpose(1, 2), vc_m).view(Bsz, nc, H, N, P)
            g_last_exp = torch.exp(g[..., -1]).unsqueeze(-1).unsqueeze(-1) # [B,nc,H,1,1]

            S = torch.zeros(Bsz, H, N, P, device=x.device, dtype=torch.float32)
            S_prev_list = [S]
            for c in range(nc - 1):
                S = g_last_exp[:, c] * S + dS_all[:, c]
                S_prev_list.append(S)
            S_prev = torch.stack(S_prev_list, dim=1)                       # [B,nc,H,N,P]
            Y_inter = torch.bmm(Cc_m, S_prev.reshape(M, N, P))             # [M,C,P]
            y = Y_intra.float() + torch.exp(g).reshape(M, C, 1) * Y_inter

        y = y.view(Bsz, nc, H, C, P).transpose(2, 3).reshape(Bsz, Tp, H * P)
        y = y[:, :T]
        y = self.h_norm(y.to(x.dtype)).float() + u.float() * self.D.float()
        y = y * F.silu(z.float())
        out = self.out_proj(y.to(x.dtype)) * self.res_scale.to(x.dtype)
        return out * allow    # read mask


def manas_recurrent_reference(module: SankhyaManasSSD, x, tier_ids, trust_mask,
                             protected=None):
    """Token-by-token recurrent form of SankhyaManasSSD, for exactness tests.
    Returns the pre-norm scan output y_scan [B,T,H,P] (before h_norm/D/z),
    computed with the same projections. Chunked forward must match the
    same quantity; the test file recomputes it via a hooked copy.
    """
    Bsz, T, _ = x.shape
    H, P, N = module.H, module.P, module.N
    if protected is None:
        protected = protected_predicate(tier_ids)
    u, z, log_a, Bm, Cm, v, allow = module._project(x, protected)
    a = torch.exp(log_a)                                   # [B,T,H]
    S = torch.zeros(Bsz, H, N, P, device=x.device, dtype=torch.float32)
    ys = []
    for t in range(T):
        S = a[:, t].view(Bsz, H, 1, 1) * S + torch.einsum(
            'bhn,bhp->bhnp', Bm[:, t], v[:, t])
        ys.append(torch.einsum('bhn,bhnp->bhp', Cm[:, t], S))
    return torch.stack(ys, dim=1)                          # [B,T,H,P]

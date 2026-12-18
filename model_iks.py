"""
IKS-Transformer (Indian Knowledge Systems Transformer) & Parameter-Matched DenseBaseline.

Strictly FP16-safe for NVIDIA T4 GPUs (float32 reductions for exp/log/softmax/scan/evidence).
Supports CLI ablation flags:
  --no-panini, --no-manas, --no-nyaya, --no-ahankara,
  --no-mimamsa, --no-buddhi, --no-syadvada
"""

from dataclasses import dataclass
import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


@dataclass
class IKSConfig:
    root_vocab_size: int = 512
    op_vocab_size: int = 64
    num_tiers: int = 4
    max_seq_len: int = 256
    d_model: int = 384
    n_heads: int = 8
    n_layers: int = 3
    d_ff: int = 2432
    # Manas (Selective SSM)
    ssm_d_inner: int = 384
    ssm_dt_rank: int = 48
    # Ahankara (Boundary Registers)
    r_num: int = 8
    r_d_ff: int = 1024
    # Buddhi (Weight-Tied ACT Loop)
    buddhi_steps: int = 2
    # Task heads
    num_classes_a: int = 16
    num_classes_b: int = 16
    num_classes_c: int = 4
    # Syadvada loss hyperparams
    syadvada_beta: float = 0.5
    syadvada_gamma: float = 0.01
    dropout: float = 0.05
    # Ablation switches (True = enabled)
    use_panini: bool = True
    use_manas: bool = True
    use_nyaya: bool = True
    use_ahankara: bool = True
    use_mimamsa: bool = True
    use_buddhi: bool = True
    use_syadvada: bool = True


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        norm = x_f * torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (norm * self.weight.float()).to(x.dtype)


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, max_seq_len: int = 256, base: float = 10000.0):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
        t = torch.arange(max_seq_len).float()
        freqs = torch.outer(t, inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        self.register_buffer("cos_cached", emb.cos()[None, None, :, :], persistent=False)
        self.register_buffer("sin_cached", emb.sin()[None, None, :, :], persistent=False)

    def forward(self, seq_len: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.cos_cached[:, :, :seq_len, :], self.sin_cached[:, :, :seq_len, :]


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, T, Dh]
    d = x.shape[-1]
    x1, x2 = x[..., : d // 2], x[..., d // 2 :]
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


def _parallel_associative_scan(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """
    Exact parallel Hillis-Steele associative scan in float32 for linear recurrence:
        h_t = a_t * h_{t-1} + b_t,   h_{-1} = 0
    a, b: [B, T, D] (float32), with a_t in (0, 1) strictly (Hurwitz-stable).
    Runs in O(log2(T)) vectorized steps (8 steps for T=256).
    """
    seq_len = a.shape[1]
    a_cur = a.float()
    b_cur = b.float()
    stride = 1
    while stride < seq_len:
        a_next_tail = a_cur[:, stride:] * a_cur[:, :-stride]
        b_next_tail = a_cur[:, stride:] * b_cur[:, :-stride] + b_cur[:, stride:]
        a_cur = torch.cat([a_cur[:, :stride], a_next_tail], dim=1)
        b_cur = torch.cat([b_cur[:, :stride], b_next_tail], dim=1)
        stride *= 2
    return b_cur


class SankhyaManasSSM(nn.Module):
    """
    2. Sankhya Manas: Hurwitz-Stable Diagonal Selective SSM.
    - Strictly negative continuous decay: A = -torch.exp(A_log)
    - Discretized decay: a_t = exp(A * delta_t) in (0, 1) strictly
    - Selective input-dependent delta_t, B_t, C_t across d_inner diagonal channels
    - Security masking: Masks residual additions to 0 on protected positions
      (tier_ids >= 2 or trust_mask == 1) so untrusted tokens cannot leak state
      into protected/trusted positions via recurrence.
    """

    def __init__(self, d_model: int, d_inner: int, dt_rank: int):
        super().__init__()
        self.d_model = d_model
        self.d_inner = d_inner
        self.dt_rank = dt_rank

        self.norm = RMSNorm(d_model)
        self.in_proj = nn.Linear(d_model, d_inner * 2, bias=False)
        # Selective delta_t, B_t, C_t projections
        self.dt_down = nn.Linear(d_inner, dt_rank, bias=False)
        self.dt_proj = nn.Linear(dt_rank, d_inner, bias=True)
        self.B_proj = nn.Linear(d_inner, d_inner, bias=False)
        self.C_proj = nn.Linear(d_inner, d_inner, bias=False)

        # Multi-timescale log-uniform initialization for A = -exp(A_log) < 0
        a_init = torch.exp(torch.linspace(math.log(0.05), math.log(4.0), d_inner))
        self.A_log = nn.Parameter(torch.log(a_init))
        self.D = nn.Parameter(torch.ones(d_inner))
        self.h_norm = RMSNorm(d_inner)
        self.out_proj = nn.Linear(d_inner, d_model, bias=False)
        self.res_scale = nn.Parameter(torch.full((d_model,), 0.1))

    def forward(
        self,
        x: torch.Tensor,
        tier_ids: torch.Tensor,
        trust_mask: torch.Tensor,
    ) -> torch.Tensor:
        # x: [B, T, D]
        x_norm = self.norm(x)
        xz = self.in_proj(x_norm)
        u, z = xz.chunk(2, dim=-1)  # [B, T, d_inner]
        u = F.silu(u)

        # Selective parameters computed in float32 for numerical safety
        delta = F.softplus(self.dt_proj(self.dt_down(u)).float()).clamp(min=1e-4, max=5.0)
        B_sel = torch.tanh(self.B_proj(u).float())
        C_sel = self.C_proj(u).float()

        # Strictly negative continuous decay A = -exp(A_log)
        A = -torch.exp(self.A_log.float())  # [d_inner], strictly < 0

        # a_t = exp(A * delta_t) strictly in (0, 1)
        a_t = torch.exp(delta * A.view(1, 1, -1))  # [B, T, d_inner]
        u_f = u.float()
        b_t = (1.0 - a_t) * (u_f * B_sel)  # Bounded ZOH-style input injection

        if self.training and x.requires_grad and x.shape[0] >= 32:
            h = checkpoint(_parallel_associative_scan, a_t, b_t, use_reentrant=False)
        else:
            h = _parallel_associative_scan(a_t, b_t)

        y = self.h_norm(h).float() * C_sel + u_f * self.D.float()
        y = y * F.silu(z.float())
        out = self.out_proj(y.to(x.dtype)) * self.res_scale.to(x.dtype)

        # Mask Manas residual additions to 0 on protected control positions (tier >= 2 or trusted)
        protected = (tier_ids >= 2) | (trust_mask > 0)
        allow_mask = (~protected).unsqueeze(-1).to(out.dtype)
        return out * allow_mask


class PaniniMimamsaAttention(nn.Module):
    """
    1. Paninian Disentangled Attention (Semantic H/2 on d_r, Syntactic H/2 on d_a)
    4. Mimamsa Precedence Bias: Softplus(theta) * max(0, p_j - p_i)
       + Hard -inf security mask blocking protected queries (tier >= 2 or trusted)
         from attending to untrusted keys (trust_mask == 0).
    """

    def __init__(self, cfg: IKSConfig):
        super().__init__()
        self.d_model = cfg.d_model
        self.n_heads = cfg.n_heads
        assert cfg.d_model % cfg.n_heads == 0
        assert cfg.n_heads % 2 == 0
        self.head_dim = cfg.d_model // cfg.n_heads
        self.half_heads = cfg.n_heads // 2
        self.d_r = cfg.d_model // 2
        self.d_a = cfg.d_model - self.d_r
        assert self.d_r == self.d_a == self.half_heads * self.head_dim

        self.use_panini = cfg.use_panini
        self.use_mimamsa = cfg.use_mimamsa

        self.norm = RMSNorm(cfg.d_model)
        self.rope = RotaryEmbedding(self.head_dim, cfg.max_seq_len)

        if self.use_panini:
            # Separate semantic (root) and syntactic (operator) projections
            self.q_sem = nn.Linear(self.d_r, self.d_r, bias=False)
            self.k_sem = nn.Linear(self.d_r, self.d_r, bias=False)
            self.v_sem = nn.Linear(self.d_r, self.d_r, bias=False)

            self.q_syn = nn.Linear(self.d_a, self.d_a, bias=False)
            self.k_syn = nn.Linear(self.d_a, self.d_a, bias=False)
            self.v_syn = nn.Linear(self.d_a, self.d_a, bias=False)
        else:
            # Standard coupled projections
            self.q_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
            self.k_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
            self.v_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

        self.o_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.attn_drop = nn.Dropout(cfg.dropout)

        if self.use_mimamsa:
            # Learnable per-head precedence scaling theta (Softplus(-1.5) ~ 0.20 initially)
            self.mimamsa_theta = nn.Parameter(torch.full((cfg.n_heads,), -1.5))

        causal = torch.tril(torch.ones(cfg.max_seq_len, cfg.max_seq_len, dtype=torch.bool))
        self.register_buffer("causal_mask", causal, persistent=False)

    def _compute_attn(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        tier_ids: torch.Tensor,
        trust_mask: torch.Tensor,
        theta_slice: Optional[torch.Tensor],
    ) -> torch.Tensor:
        # q, k, v: [B, H, T, Dh]
        B, H, T, Dh = q.shape
        cos, sin = self.rope(T)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        # Compute attention logits in float32 for stability with -inf and Softplus bias
        scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) / math.sqrt(Dh)

        # Causal mask: i >= j allowed
        allowed = self.causal_mask[:T, :T].unsqueeze(0).unsqueeze(0)  # [1, 1, T, T]

        if self.use_mimamsa:
            # Precedence bias: Softplus(theta) * max(0, p_j - p_i)
            # p_i: query tier [B, 1, T, 1], p_j: key tier [B, 1, 1, T]
            p_i = tier_ids.float().unsqueeze(1).unsqueeze(-1)
            p_j = tier_ids.float().unsqueeze(1).unsqueeze(-2)
            prec_diff = torch.clamp(p_j - p_i, min=0.0)
            scale = F.softplus(theta_slice.float()).view(1, H, 1, 1)
            scores = scores + scale * prec_diff

            # Hard security mask: protected queries (tier >= 2 or trusted) cannot attend to untrusted keys
            protected_q = ((tier_ids >= 2) | (trust_mask > 0)).unsqueeze(1).unsqueeze(-1)  # [B, 1, T, 1]
            untrusted_k = (trust_mask == 0).unsqueeze(1).unsqueeze(-2)  # [B, 1, 1, T]
            forbidden = protected_q & untrusted_k
            allowed = allowed & (~forbidden)

        scores = scores.masked_fill(~allowed, float("-inf"))
        attn_weights = torch.softmax(scores, dim=-1)
        attn_weights = torch.nan_to_num(attn_weights, nan=0.0)
        attn_weights = self.attn_drop(attn_weights)
        out = torch.matmul(attn_weights, v.float()).to(q.dtype)
        return out

    def forward(
        self,
        x: torch.Tensor,
        tier_ids: torch.Tensor,
        trust_mask: torch.Tensor,
    ) -> torch.Tensor:
        B, T, _ = x.shape
        h = self.norm(x)

        if self.use_panini:
            h_sem = h[..., : self.d_r]
            h_syn = h[..., self.d_r :]

            q_sem = self.q_sem(h_sem).view(B, T, self.half_heads, self.head_dim).transpose(1, 2)
            k_sem = self.k_sem(h_sem).view(B, T, self.half_heads, self.head_dim).transpose(1, 2)
            v_sem = self.v_sem(h_sem).view(B, T, self.half_heads, self.head_dim).transpose(1, 2)

            q_syn = self.q_syn(h_syn).view(B, T, self.half_heads, self.head_dim).transpose(1, 2)
            k_syn = self.k_syn(h_syn).view(B, T, self.half_heads, self.head_dim).transpose(1, 2)
            v_syn = self.v_syn(h_syn).view(B, T, self.half_heads, self.head_dim).transpose(1, 2)

            q = torch.cat([q_sem, q_syn], dim=1)
            k = torch.cat([k_sem, k_syn], dim=1)
            v = torch.cat([v_sem, v_syn], dim=1)
            theta = self.mimamsa_theta if self.use_mimamsa else None
            out = self._compute_attn(q, k, v, tier_ids, trust_mask, theta)
            concat = out.transpose(1, 2).contiguous().view(B, T, self.d_model)
        else:
            q = self.q_proj(h).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
            k = self.k_proj(h).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
            v = self.v_proj(h).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
            theta = self.mimamsa_theta if self.use_mimamsa else None
            out = self._compute_attn(q, k, v, tier_ids, trust_mask, theta)
            concat = out.transpose(1, 2).contiguous().view(B, T, self.d_model)

        return self.o_proj(concat)


class NavyaNyayaVyaptiGate(nn.Module):
    """
    6. Navya-Nyaya Typed Residual Stream [context | parametric | derived].
    Causally masked bilinear Vyapti gate checking compatibility between
    derived position j and past/current context positions i <= j (no future leakage).
    Multiplies derived slice by gate g_j in (0, 1).
    Also respects security isolation for protected positions.
    """

    def __init__(self, d_model: int, max_seq_len: int):
        super().__init__()
        assert d_model % 3 == 0, "d_model must be divisible by 3 for [context | parametric | derived]"
        self.d_slice = d_model // 3
        self.norm_ctx = RMSNorm(self.d_slice)
        self.norm_der = RMSNorm(self.d_slice)
        # Bilinear compatibility matrix W_vyapti
        self.W_vyapti = nn.Linear(self.d_slice, self.d_slice, bias=False)
        self.gate_proj = nn.Linear(self.d_slice, self.d_slice, bias=True)
        # Initialize bias so gate starts open (~0.88) across multi-step Buddhi rollouts
        nn.init.constant_(self.gate_proj.bias, 2.0)

        causal = torch.tril(torch.ones(max_seq_len, max_seq_len, dtype=torch.bool))
        self.register_buffer("causal_mask", causal, persistent=False)

    def forward(
        self,
        x: torch.Tensor,
        tier_ids: torch.Tensor,
        trust_mask: torch.Tensor,
        enforce_security: bool = True,
    ) -> torch.Tensor:
        B, T, _ = x.shape
        x_ctx, x_par, x_der = torch.split(x, self.d_slice, dim=-1)

        k_ctx = self.norm_ctx(x_ctx)  # [B, T, d_slice]
        q_der = self.W_vyapti(self.norm_der(x_der))  # [B, T, d_slice]

        # Bilinear compatibility scores [B, T_der(j), T_ctx(i)] in float32
        scores = torch.matmul(q_der.float(), k_ctx.float().transpose(-2, -1)) / math.sqrt(
            self.d_slice
        )

        # Strictly causal mask: i <= j (no future leakage)
        allowed = self.causal_mask[:T, :T].unsqueeze(0)  # [1, T, T]
        if enforce_security:
            protected_j = ((tier_ids >= 2) | (trust_mask > 0)).unsqueeze(-1)  # [B, T, 1]
            untrusted_i = (trust_mask == 0).unsqueeze(-2)  # [B, 1, T]
            allowed = allowed & (~(protected_j & untrusted_i))

        scores = scores.masked_fill(~allowed, float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        weights = torch.nan_to_num(weights, nan=0.0)

        # Grounded context representation for each position j
        grounded_ctx = torch.matmul(weights, k_ctx.float())  # [B, T, d_slice]
        # Bilinear compatibility interaction -> Vyapti gate g_j in (0, 1)
        compat = (q_der.float() * grounded_ctx).to(x.dtype)
        g_j = torch.sigmoid(self.gate_proj(compat).float()).to(x.dtype)

        x_der_gated = x_der * g_j
        return torch.cat([x_ctx, x_par, x_der_gated], dim=-1)


class AhankaraRegisterBlock(nn.Module):
    """
    3. Ahankara Asymmetric Boundary Registers.
    Learnable registers R: [B, R_num, D] cross-attending ONLY to authenticated
    trusted tokens (trust_mask == 1), masking out untrusted spans (-inf).
    Enforces exact noninterference invariant: ||d(R_out) / d(X_untrusted)||_F == 0.
    """

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.0):
        super().__init__()
        self.d_model = d_model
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

    def forward(
        self,
        r: torch.Tensor,
        x: torch.Tensor,
        trust_mask: torch.Tensor,
    ) -> torch.Tensor:
        # r: [B, R_num, D], x: [B, T, D], trust_mask: [B, T] (1 = trusted, 0 = untrusted)
        B, R_num, D = r.shape
        T = x.shape[1]

        # Zero out untrusted positions BEFORE projection to make d(R)/d(X_untrusted) strictly 0.0
        trusted_bool = trust_mask > 0  # [B, T]
        x_trusted = x * trusted_bool.unsqueeze(-1).to(x.dtype)

        r_norm = self.norm_r(r)
        x_norm = self.norm_x(x_trusted) * trusted_bool.unsqueeze(-1).to(x.dtype)

        q = self.q_proj(r_norm).view(B, R_num, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x_norm).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x_norm).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) / math.sqrt(self.head_dim)
        # Mask out untrusted keys with -inf
        key_mask = trusted_bool.unsqueeze(1).unsqueeze(2)  # [B, 1, 1, T]
        scores = scores.masked_fill(~key_mask, float("-inf"))

        has_trusted = trusted_bool.any(dim=-1, keepdim=True).unsqueeze(1).unsqueeze(-1)  # [B, 1, 1, 1]
        attn = torch.softmax(scores, dim=-1)
        attn = torch.nan_to_num(attn, nan=0.0) * has_trusted.float()

        out = torch.matmul(attn, v.float()).to(r.dtype)
        out = out.transpose(1, 2).contiguous().view(B, R_num, D)
        r = r + self.o_proj(out)
        r = r + self.ffn(self.norm_ff(r))
        return r


class BuddhiCell(nn.Module):
    """
    Single weight-tied IKS Transformer cell combining:
      - Panini Disentangled Attention + Mimamsa Precedence Bias & Hard Security Mask
      - Sankhya Manas Hurwitz-Stable Selective SSM (masked on protected positions)
      - SwiGLU Parametric FFN
      - Navya-Nyaya Typed Residual Stream + Causal Bilinear Vyapti Gate
      - Ahankara Asymmetric Boundary Registers
    Executed N=2 steps with differentiable ACT halting weights w_i^(k) summing to 1.
    """

    def __init__(self, cfg: IKSConfig):
        super().__init__()
        self.cfg = cfg
        self.attn = PaniniMimamsaAttention(cfg)
        self.manas = (
            SankhyaManasSSM(cfg.d_model, cfg.ssm_d_inner, cfg.ssm_dt_rank)
            if cfg.use_manas
            else None
        )
        self.ffn_norm = RMSNorm(cfg.d_model)
        self.ffn = SwiGLU(cfg.d_model, cfg.d_ff, dropout=cfg.dropout)
        self.vyapti = (
            NavyaNyayaVyaptiGate(cfg.d_model, cfg.max_seq_len) if cfg.use_nyaya else None
        )
        self.ahankara = (
            AhankaraRegisterBlock(cfg.d_model, cfg.n_heads, cfg.r_d_ff, dropout=cfg.dropout)
            if cfg.use_ahankara
            else None
        )

        self.n_steps = cfg.buddhi_steps if cfg.use_buddhi else 1
        if cfg.use_buddhi:
            self.step_emb = nn.Parameter(torch.randn(cfg.buddhi_steps, 1, 1, cfg.d_model) * 0.02)
            self.halt_proj = nn.Linear(cfg.d_model, 1, bias=True)
            nn.init.constant_(self.halt_proj.bias, 0.0)

    def _step_once(
        self,
        x: torch.Tensor,
        r: Optional[torch.Tensor],
        tier_ids: torch.Tensor,
        trust_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        # 1 + 4: Panini Disentangled Attention + Mimamsa Bias/Mask
        x = x + self.attn(x, tier_ids, trust_mask)
        # 2: Sankhya Manas Selective SSM (masked to 0 on protected positions)
        if self.manas is not None:
            x = x + self.manas(x, tier_ids, trust_mask)
        # Parametric FFN
        x = x + self.ffn(self.ffn_norm(x))
        # 6: Navya-Nyaya Vyapti Gate on derived slice
        if self.vyapti is not None:
            x = self.vyapti(x, tier_ids, trust_mask, enforce_security=self.cfg.use_mimamsa)
        # 3: Ahankara Boundary Registers cross-attending only to trusted tokens
        if self.ahankara is not None and r is not None:
            r = self.ahankara(r, x, trust_mask)
        return x, r

    def forward(
        self,
        x: torch.Tensor,
        r: Optional[torch.Tensor],
        tier_ids: torch.Tensor,
        trust_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        if not self.cfg.use_buddhi or self.n_steps == 1:
            x_out, r_out = self._step_once(x, r, tier_ids, trust_mask)
            return x_out, r_out, None

        B, T, _ = x.shape
        rem = torch.ones(B, T, 1, device=x.device, dtype=torch.float32)
        x_acc = torch.zeros_like(x, dtype=torch.float32)
        r_acc = torch.zeros_like(r, dtype=torch.float32) if r is not None else None
        weights_list = []

        x_cur = x
        r_cur = r
        for k in range(self.n_steps):
            x_in = x_cur + self.step_emb[k].to(x_cur.dtype)
            x_cur, r_cur = self._step_once(x_in, r_cur, tier_ids, trust_mask)

            if k < self.n_steps - 1:
                h_k = torch.sigmoid(self.halt_proj(x_cur).float())
                w_k = rem * h_k
                rem = rem - w_k
            else:
                w_k = rem

            weights_list.append(w_k)
            x_acc = x_acc + w_k * x_cur.float()
            if r_acc is not None and r_cur is not None:
                # Register step weight: uniform over steps (independent of untrusted tokens!)
                # Wait: compute register weight from trusted-only mean or fixed 1/N to guarantee
                # exact noninterference ||d(R_out)/d(X_untrusted)||_F == 0!
                r_acc = r_acc + (1.0 / self.n_steps) * r_cur.float()

        halting_weights = torch.cat(weights_list, dim=-1)  # [B, T, N], sums to 1.0
        r_out = r_acc.to(r.dtype) if r_acc is not None else None
        return x_acc.to(x.dtype), r_out, halting_weights


class SyadvadaEvidentialHead(nn.Module):
    """
    7. Jaina Syadvada 4-State Evidential Head & Loss.
    Dual Softplus evidence heads e_pos, e_neg >= 0 yielding exact normalized probabilities:
      P_U = exp(-e_pos - e_neg)                   (Unknown)
      P_S = (1 - exp(-e_pos)) * exp(-e_neg)       (Support)
      P_R = exp(-e_pos) * (1 - exp(-e_neg))       (Refute)
      P_C = (1 - exp(-e_pos)) * (1 - exp(-e_neg)) (Conflict)
    Canonical class ordering: [Support (0), Refute (1), Unknown (2), Conflict (3)].
    Loss: NLL + beta * Brier + gamma * (e_pos + e_neg).
    """

    def __init__(self, d_in: int, beta: float = 0.5, gamma: float = 0.01):
        super().__init__()
        self.beta = beta
        self.gamma = gamma
        self.proj = nn.Sequential(
            nn.Linear(d_in, d_in // 2),
            nn.SiLU(),
            nn.Linear(d_in // 2, 2),
        )

    def forward(self, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        raw = self.proj(h).float()  # float32 for sensitive exp/log/softplus
        e_pos = F.softplus(raw[..., 0]).clamp(max=20.0)
        e_neg = F.softplus(raw[..., 1]).clamp(max=20.0)

        a = torch.exp(-e_pos)
        b = torch.exp(-e_neg)
        one_minus_a = -torch.expm1(-e_pos)
        one_minus_b = -torch.expm1(-e_neg)

        p_u = a * b
        p_s = one_minus_a * b
        p_r = a * one_minus_b
        p_c = one_minus_a * one_minus_b

        probs = torch.stack([p_s, p_r, p_u, p_c], dim=-1)  # [B, 4], sums to 1.0
        return probs, e_pos, e_neg

    def compute_loss(
        self,
        probs: torch.Tensor,
        e_pos: torch.Tensor,
        e_neg: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        probs_f = probs.float()
        target_p = probs_f.gather(-1, targets.unsqueeze(-1)).squeeze(-1).clamp(min=1e-7)
        nll = -torch.log(target_p).mean()
        one_hot = F.one_hot(targets, num_classes=4).float()
        brier = ((probs_f - one_hot) ** 2).sum(dim=-1).mean()
        reg = (e_pos.float() + e_neg.float()).mean()
        return nll + self.beta * brier + self.gamma * reg


class IKSTransformer(nn.Module):
    """Unified modular IKS-Transformer supporting all 7 components and ablations."""

    def __init__(self, cfg: IKSConfig):
        super().__init__()
        self.cfg = cfg
        self.d_r = cfg.d_model // 2
        self.d_a = cfg.d_model - self.d_r

        # 1. Paninian Factorized Embeddings vs Entangled Embeddings
        if cfg.use_panini:
            self.root_emb = nn.Embedding(cfg.root_vocab_size, self.d_r)
            self.op_emb = nn.Embedding(cfg.op_vocab_size, self.d_a)
            # Tier metadata embedded separately into both halves? Add to full d_model
            self.tier_emb = nn.Embedding(cfg.num_tiers, cfg.d_model)
        else:
            self.root_emb = nn.Embedding(cfg.root_vocab_size, cfg.d_model)
            self.op_emb = nn.Embedding(cfg.op_vocab_size, cfg.d_model)
            self.tier_emb = nn.Embedding(cfg.num_tiers, cfg.d_model)

        self.emb_drop = nn.Dropout(cfg.dropout)

        # 3. Ahankara learnable registers
        if cfg.use_ahankara:
            self.registers = nn.Parameter(torch.randn(1, cfg.r_num, cfg.d_model) * 0.02)
        else:
            self.registers = None

        # Stack of Buddhi weight-tied cells
        self.layers = nn.ModuleList([BuddhiCell(cfg) for _ in range(cfg.n_layers)])
        self.final_norm = RMSNorm(cfg.d_model)
        if cfg.use_ahankara:
            self.r_final_norm = RMSNorm(cfg.d_model)

        # Track heads
        self.head_a = nn.Linear(cfg.d_model, cfg.num_classes_a)
        b_in_dim = cfg.d_model * 2 if cfg.use_ahankara else cfg.d_model
        self.head_b = nn.Sequential(
            nn.Linear(b_in_dim, cfg.d_model),
            nn.SiLU(),
            nn.Linear(cfg.d_model, cfg.num_classes_b),
        )
        if cfg.use_syadvada:
            self.head_c = SyadvadaEvidentialHead(
                cfg.d_model, beta=cfg.syadvada_beta, gamma=cfg.syadvada_gamma
            )
        else:
            self.head_c = nn.Sequential(
                nn.Linear(cfg.d_model, cfg.d_model // 2),
                nn.SiLU(),
                nn.Linear(cfg.d_model // 2, cfg.num_classes_c),
            )

        self._init_weights()

    def _init_weights(self):
        eff_layers = self.cfg.n_layers * (self.cfg.buddhi_steps if self.cfg.use_buddhi else 1)
        resid_std = 0.02 / math.sqrt(2.0 * max(1, eff_layers))
        for name, m in self.named_modules():
            if isinstance(m, nn.Linear):
                if name.endswith(("o_proj", "w_down", "out_proj")):
                    nn.init.normal_(m.weight, mean=0.0, std=resid_std)
                else:
                    nn.init.normal_(m.weight, mean=0.0, std=0.02)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def embed_inputs(
        self,
        root_ids: torch.Tensor,
        op_ids: torch.Tensor,
        tier_ids: torch.Tensor,
    ) -> torch.Tensor:
        if self.cfg.use_panini:
            x_r = self.root_emb(root_ids)
            x_a = self.op_emb(op_ids)
            x = torch.cat([x_r, x_a], dim=-1)
        else:
            x = self.root_emb(root_ids) + self.op_emb(op_ids)
        x = x + self.tier_emb(tier_ids)
        return self.emb_drop(x)

    def forward_from_embeddings(
        self,
        x: torch.Tensor,
        tier_ids: torch.Tensor,
        trust_mask: torch.Tensor,
        track: str = "A",
    ) -> Dict[str, torch.Tensor]:
        B = x.shape[0]
        r = self.registers.expand(B, -1, -1) if self.registers is not None else None
        all_halt_weights = []

        for layer in self.layers:
            x, r, w_halt = layer(x, r, tier_ids, trust_mask)
            if w_halt is not None:
                all_halt_weights.append(w_halt)

        x_out = self.final_norm(x)
        r_out = self.r_final_norm(r) if r is not None else None

        # Readout from final query position t = T - 1
        h_last = x_out[:, -1, :]
        out: Dict[str, torch.Tensor] = {"x_out": x_out}
        if r_out is not None:
            out["r_out"] = r_out
        if all_halt_weights:
            out["halt_weights"] = torch.stack(all_halt_weights, dim=0)  # [L, B, T, N]

        if track == "A":
            out["logits"] = self.head_a(h_last).float()
        elif track == "B":
            if r_out is not None:
                r_pool = r_out.mean(dim=1)
                h_b = torch.cat([h_last, r_pool], dim=-1)
            else:
                h_b = h_last
            out["logits"] = self.head_b(h_b).float()
        elif track == "C":
            if self.cfg.use_syadvada:
                probs, e_pos, e_neg = self.head_c(h_last)
                out["probs"] = probs
                out["e_pos"] = e_pos
                out["e_neg"] = e_neg
            else:
                logits = self.head_c(h_last).float()
                out["logits"] = logits
                out["probs"] = torch.softmax(logits, dim=-1)
        else:
            raise ValueError(f"Unknown track: {track}")
        return out

    def forward(
        self,
        root_ids: torch.Tensor,
        op_ids: torch.Tensor,
        tier_ids: torch.Tensor,
        trust_mask: torch.Tensor,
        track: str = "A",
    ) -> Dict[str, torch.Tensor]:
        x = self.embed_inputs(root_ids, op_ids, tier_ids)
        return self.forward_from_embeddings(x, tier_ids, trust_mask, track=track)

    def compute_loss(self, out: Dict[str, torch.Tensor], targets: torch.Tensor, track: str) -> torch.Tensor:
        if track == "C" and self.cfg.use_syadvada:
            return self.head_c.compute_loss(out["probs"], out["e_pos"], out["e_neg"], targets)
        return F.cross_entropy(out["logits"].float(), targets)


# ==============================================================================
# Parameter-Matched Llama-style DenseBaseline
# ==============================================================================


class LlamaAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, max_seq_len: int, dropout: float = 0.05):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.rope = RotaryEmbedding(self.head_dim, max_seq_len)
        self.drop = nn.Dropout(dropout)
        causal = torch.tril(torch.ones(max_seq_len, max_seq_len, dtype=torch.bool))
        self.register_buffer("causal_mask", causal, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        cos, sin = self.rope(T)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) / math.sqrt(self.head_dim)
        scores = scores.masked_fill(~self.causal_mask[:T, :T].unsqueeze(0).unsqueeze(0), float("-inf"))
        attn = self.drop(torch.softmax(scores, dim=-1))
        out = torch.matmul(attn, v.float()).to(x.dtype)
        return self.o_proj(out.transpose(1, 2).contiguous().view(B, T, self.d_model))


class LlamaBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, max_seq_len: int, dropout: float = 0.05):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = LlamaAttention(d_model, n_heads, max_seq_len, dropout=dropout)
        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, d_ff, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


class DenseBaseline(nn.Module):
    """Parameter-matched Llama-style dense transformer baseline (~18M params, depth 8)."""

    def __init__(self, cfg: IKSConfig, n_layers: int = 6, d_ff: int = 2048):
        super().__init__()
        self.cfg = cfg
        self.root_emb = nn.Embedding(cfg.root_vocab_size, cfg.d_model)
        self.op_emb = nn.Embedding(cfg.op_vocab_size, cfg.d_model)
        self.tier_emb = nn.Embedding(cfg.num_tiers, cfg.d_model)
        self.emb_drop = nn.Dropout(cfg.dropout)

        self.layers = nn.ModuleList(
            [
                LlamaBlock(cfg.d_model, cfg.n_heads, d_ff, cfg.max_seq_len, dropout=cfg.dropout)
                for _ in range(n_layers)
            ]
        )
        self.final_norm = RMSNorm(cfg.d_model)
        self.head_a = nn.Linear(cfg.d_model, cfg.num_classes_a)
        self.head_b = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_model),
            nn.SiLU(),
            nn.Linear(cfg.d_model, cfg.num_classes_b),
        )
        self.head_c = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_model // 2),
            nn.SiLU(),
            nn.Linear(cfg.d_model // 2, cfg.num_classes_c),
        )
        self._init_weights()

    def _init_weights(self):
        resid_std = 0.02 / math.sqrt(2.0 * len(self.layers))
        for name, m in self.named_modules():
            if isinstance(m, nn.Linear):
                if name.endswith(("o_proj", "w_down")):
                    nn.init.normal_(m.weight, mean=0.0, std=resid_std)
                else:
                    nn.init.normal_(m.weight, mean=0.0, std=0.02)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(
        self,
        root_ids: torch.Tensor,
        op_ids: torch.Tensor,
        tier_ids: torch.Tensor,
        trust_mask: torch.Tensor,
        track: str = "A",
    ) -> Dict[str, torch.Tensor]:
        x = self.emb_drop(self.root_emb(root_ids) + self.op_emb(op_ids) + self.tier_emb(tier_ids))
        for layer in self.layers:
            x = layer(x)
        x_out = self.final_norm(x)
        h_last = x_out[:, -1, :]
        out: Dict[str, torch.Tensor] = {"x_out": x_out}
        if track == "A":
            out["logits"] = self.head_a(h_last).float()
        elif track == "B":
            out["logits"] = self.head_b(h_last).float()
        elif track == "C":
            logits = self.head_c(h_last).float()
            out["logits"] = logits
            out["probs"] = torch.softmax(logits, dim=-1)
        else:
            raise ValueError(f"Unknown track: {track}")
        return out

    def compute_loss(self, out: Dict[str, torch.Tensor], targets: torch.Tensor, track: str) -> torch.Tensor:
        return F.cross_entropy(out["logits"].float(), targets)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

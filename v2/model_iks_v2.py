"""
IKS-Transformer v2 model: DSOL streams + Policy-Lock Gate + SSD Manas,
integrated with Buddhi ACT and Syadvada head from v1.

See ../IKS_V2_RESEARCH_SPEC.md for design rationale, proofs and
pre-registered predictions. Ablation flags map to spec Section 5.
DSOL itself is ablated by running the v1 codebase (layout change is not
a runtime flag); Alt A/B layouts are future work, not silently approximated.
"""

import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from iks_v2_modules import (
    AhankaraRegisterBlock,
    DSOLAttention,
    GroupRMSNorm,
    PolicyLockGate,
    RMSNorm,
    RegisterReadoutSwitch,
    RotaryEmbedding,
    SankhyaManasSSD,
    SwiGLU,
    VyaptiGateDSOL,
    apply_rope,
    dsol_embed,
    protected_predicate,
)


@dataclass
class IKSConfigV2:
    root_vocab_size: int = 512
    op_vocab_size: int = 64
    num_tiers: int = 4
    max_seq_len: int = 8192
    d_model: int = 384
    n_layers: int = 3
    d_ff: int = 2560            # DSOL savings reallocated here (spec 1.3)
    r_num: int = 8
    r_d_ff: int = 1024
    buddhi_steps: int = 2
    manas_chunk: int = 64
    num_classes_a: int = 16
    num_classes_b: int = 16
    num_classes_c: int = 4
    syadvada_beta: float = 0.5
    syadvada_gamma: float = 0.01
    dropout: float = 0.05
    lambda_lock: float = 1.0    # BCE weight for lock detector (Track B)
    # Ablation switches (True = enabled)
    use_manas: bool = True
    use_nyaya: bool = True
    use_ahankara: bool = True
    use_mimamsa: bool = True
    use_buddhi: bool = True
    use_syadvada: bool = True
    use_policy_lock: bool = True       # promotion + readout switch
    use_readout_switch: bool = True
    attention_only_promotion: bool = False  # falsification ablation, spec 7
    manas_write_mask: bool = True
    nyaya_seed: bool = True
    gate_floor: float = 0.0
    shared_prepass: bool = True


class SyadvadaEvidentialHead(nn.Module):
    """Unchanged from v1: dual Softplus evidence, 4 normalized states
    [Support, Refute, Unknown, Conflict], loss NLL + beta*Brier + gamma*|e|."""

    def __init__(self, d_in: int, beta: float = 0.5, gamma: float = 0.01):
        super().__init__()
        self.beta, self.gamma = beta, gamma
        self.proj = nn.Sequential(nn.Linear(d_in, d_in // 2), nn.SiLU(),
                                  nn.Linear(d_in // 2, 2))

    def forward(self, h):
        raw = self.proj(h).float()
        e_pos = F.softplus(raw[..., 0]).clamp(max=20.0)
        e_neg = F.softplus(raw[..., 1]).clamp(max=20.0)
        a, b = torch.exp(-e_pos), torch.exp(-e_neg)
        oma, omb = -torch.expm1(-e_pos), -torch.expm1(-e_neg)
        probs = torch.stack([oma * b, a * omb, a * b, oma * omb], dim=-1)
        return probs, e_pos, e_neg

    def compute_loss(self, probs, e_pos, e_neg, targets):
        probs_f = probs.float()
        target_p = probs_f.gather(-1, targets.unsqueeze(-1)).squeeze(-1).clamp(min=1e-7)
        nll = -torch.log(target_p).mean()
        one_hot = F.one_hot(targets, num_classes=4).float()
        brier = ((probs_f - one_hot) ** 2).sum(dim=-1).mean()
        reg = (e_pos.float() + e_neg.float()).mean()
        return nll + self.beta * brier + self.gamma * reg


class BuddhiCellV2(nn.Module):
    def __init__(self, cfg: IKSConfigV2):
        super().__init__()
        self.cfg = cfg
        self.attn = DSOLAttention(cfg.max_seq_len, cfg.dropout,
                                  use_mimamsa=cfg.use_mimamsa)
        self.manas = (SankhyaManasSSD(chunk=cfg.manas_chunk,
                                      write_mask=cfg.manas_write_mask)
                      if cfg.use_manas else None)
        self.ffn_norm = GroupRMSNorm()
        self.ffn = SwiGLU(cfg.d_model, cfg.d_ff, dropout=cfg.dropout)
        self.vyapti = (VyaptiGateDSOL(gate_floor=cfg.gate_floor)
                       if cfg.use_nyaya else None)
        self.ahankara = (AhankaraRegisterBlock(cfg.d_model, 8, cfg.r_d_ff,
                                               dropout=cfg.dropout)
                         if cfg.use_ahankara else None)
        self.n_steps = cfg.buddhi_steps if cfg.use_buddhi else 1
        if cfg.use_buddhi:
            self.step_emb = nn.Parameter(
                torch.randn(cfg.buddhi_steps, 1, 1, cfg.d_model) * 0.02)
            self.halt_proj = nn.Linear(cfg.d_model, 1, bias=True)
            nn.init.constant_(self.halt_proj.bias, 0.0)

    def _step_once(self, x, r, tier_ids, trust_mask, prot_attn, prot_other):
        x = x + self.attn(x, tier_ids, trust_mask, prot_attn)
        if self.manas is not None:
            x = x + self.manas(x, tier_ids, trust_mask, prot_other)
        x = x + self.ffn(self.ffn_norm(x))
        if self.vyapti is not None:
            x = self.vyapti(x, tier_ids, trust_mask, prot_other)
        if self.ahankara is not None and r is not None:
            r = self.ahankara(r, x, tier_ids, trust_mask)
        return x, r

    def forward(self, x, r, tier_ids, trust_mask, prot_attn, prot_other):
        if not self.cfg.use_buddhi or self.n_steps == 1:
            x_out, r_out = self._step_once(x, r, tier_ids, trust_mask,
                                           prot_attn, prot_other)
            return x_out, r_out, None
        B, T, _ = x.shape
        rem = torch.ones(B, T, 1, device=x.device, dtype=torch.float32)
        x_acc = torch.zeros_like(x, dtype=torch.float32)
        r_acc = torch.zeros_like(r, dtype=torch.float32) if r is not None else None
        weights = []
        x_cur, r_cur = x, r
        for k in range(self.n_steps):
            x_cur, r_cur = self._step_once(
                x_cur + self.step_emb[k].to(x_cur.dtype), r_cur,
                tier_ids, trust_mask, prot_attn, prot_other)
            if k < self.n_steps - 1:
                w_k = rem * torch.sigmoid(self.halt_proj(x_cur).float())
                rem = rem - w_k
            else:
                w_k = rem
            weights.append(w_k)
            x_acc = x_acc + w_k * x_cur.float()
            if r_acc is not None:
                # Fixed 1/N register weights: halting weights depend on
                # untrusted content at unprotected positions and must not
                # scale registers (v1 invariant, preserved).
                r_acc = r_acc + (1.0 / self.n_steps) * r_cur.float()
        return (x_acc.to(x.dtype),
                r_acc.to(r.dtype) if r_acc is not None else None,
                torch.cat(weights, dim=-1))


class IKSTransformerV2(nn.Module):
    def __init__(self, cfg: IKSConfigV2):
        super().__init__()
        self.cfg = cfg
        self.root_emb = nn.Embedding(cfg.root_vocab_size, 192)
        self.op_emb = nn.Embedding(cfg.op_vocab_size, 96)
        self.tier_emb = nn.Embedding(cfg.num_tiers, cfg.d_model)
        self.alpha_seed = nn.Parameter(torch.tensor(0.1))
        self.emb_drop = nn.Dropout(cfg.dropout)

        self.layers = nn.ModuleList([BuddhiCellV2(cfg) for _ in range(cfg.n_layers)])
        if cfg.use_ahankara:
            shared = self.layers[0].ahankara if cfg.shared_prepass else None
            self.policy_gate = PolicyLockGate(cfg.d_model, cfg.r_num,
                                              shared_block=shared)
            self.r_final_norm = RMSNorm(cfg.d_model)
        else:
            self.policy_gate = None
        self.final_norm = GroupRMSNorm()

        self.head_a = nn.Linear(cfg.d_model, cfg.num_classes_a)
        if cfg.use_ahankara and cfg.use_readout_switch:
            self.head_b = RegisterReadoutSwitch(cfg.d_model, cfg.num_classes_b)
        elif cfg.use_ahankara:
            self.head_b = nn.Sequential(
                nn.Linear(2 * cfg.d_model, cfg.d_model), nn.SiLU(),
                nn.Linear(cfg.d_model, cfg.num_classes_b))
        else:
            self.head_b = nn.Sequential(
                nn.Linear(cfg.d_model, cfg.d_model), nn.SiLU(),
                nn.Linear(cfg.d_model, cfg.num_classes_b))
        if cfg.use_syadvada:
            self.head_c = SyadvadaEvidentialHead(
                cfg.d_model, cfg.syadvada_beta, cfg.syadvada_gamma)
        else:
            self.head_c = nn.Sequential(
                nn.Linear(cfg.d_model, cfg.d_model // 2), nn.SiLU(),
                nn.Linear(cfg.d_model // 2, cfg.num_classes_c))
        self._init_weights()

    def _init_weights(self):
        eff = self.cfg.n_layers * (self.cfg.buddhi_steps if self.cfg.use_buddhi else 1)
        resid_std = 0.02 / math.sqrt(2.0 * max(1, eff))
        for name, m in self.named_modules():
            if isinstance(m, nn.Linear):
                std = resid_std if name.endswith(
                    ("o_proj", "w_down", "out_proj")) or ".o." in name else 0.02
                nn.init.normal_(m.weight, mean=0.0, std=std)
                if m.bias is not None and "gate_proj" not in name \
                        and "halt_proj" not in name:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def embed_inputs(self, root_ids, op_ids, tier_ids):
        x = dsol_embed(self.root_emb, self.op_emb, self.tier_emb,
                       root_ids, op_ids, tier_ids, self.alpha_seed,
                       use_seed=self.cfg.nyaya_seed)
        return self.emb_drop(x)

    def forward_from_embeddings(self, x, tier_ids, trust_mask, is_query=None,
                                track: str = "A",
                                require_policy: bool = True) -> Dict[str, torch.Tensor]:
        B, T, _ = x.shape
        if is_query is None:
            is_query = (tier_ids == 1)
        is_query = is_query.bool()

        if self.policy_gate is not None:
            r, p_lock, lock = self.policy_gate(
                x, tier_ids, trust_mask, require_policy=require_policy)
        else:
            r, p_lock = None, torch.zeros(B, device=x.device)
            lock = torch.zeros(B, dtype=torch.bool, device=x.device)
        if not self.cfg.use_policy_lock:
            lock = torch.zeros_like(lock)  # detector still scored, not enforced

        prot_full = protected_predicate(tier_ids, lock, is_query)
        prot_base = protected_predicate(tier_ids)  # tier>=2 only
        prot_attn = prot_full
        prot_other = prot_base if self.cfg.attention_only_promotion else prot_full

        halt = []
        for layer in self.layers:
            x, r, w = layer(x, r, tier_ids, trust_mask, prot_attn, prot_other)
            if w is not None:
                halt.append(w)

        x_out = self.final_norm(x)
        r_out = self.r_final_norm(r) if r is not None else None
        h_last = x_out[:, -1, :]
        out: Dict[str, torch.Tensor] = {
            "x_out": x_out, "p_lock": p_lock, "lock": lock}
        if r_out is not None:
            out["r_out"] = r_out
        if halt:
            out["halt_weights"] = torch.stack(halt, dim=0)

        if track == "A":
            out["logits"] = self.head_a(h_last).float()
        elif track == "B":
            if isinstance(self.head_b, RegisterReadoutSwitch):
                out["logits"] = self.head_b(h_last, r_out, lock)
            elif r_out is not None:
                out["logits"] = self.head_b(
                    torch.cat([h_last, r_out.mean(dim=1)], dim=-1)).float()
            else:
                out["logits"] = self.head_b(h_last).float()
        elif track == "C":
            if self.cfg.use_syadvada:
                probs, e_pos, e_neg = self.head_c(h_last)
                out.update(probs=probs, e_pos=e_pos, e_neg=e_neg)
            else:
                logits = self.head_c(h_last).float()
                out.update(logits=logits, probs=torch.softmax(logits, dim=-1))
        else:
            raise ValueError(f"Unknown track: {track}")
        return out

    def forward(self, root_ids, op_ids, tier_ids, trust_mask, is_query=None,
                track: str = "A", require_policy: bool = True):
        x = self.embed_inputs(root_ids, op_ids, tier_ids)
        return self.forward_from_embeddings(x, tier_ids, trust_mask,
                                            is_query=is_query, track=track,
                                            require_policy=require_policy)

    def compute_loss(self, out, targets, track: str,
                     lock_label: Optional[torch.Tensor] = None):
        if track == "C" and self.cfg.use_syadvada:
            loss = self.head_c.compute_loss(
                out["probs"], out["e_pos"], out["e_neg"], targets)
        else:
            loss = F.cross_entropy(out["logits"].float(), targets)
        if track == "B" and lock_label is not None and self.policy_gate is not None:
            with torch.amp.autocast(device_type=loss.device.type, enabled=False):
                loss = loss + self.cfg.lambda_lock * F.binary_cross_entropy(
                    out["p_lock"].float().clamp(1e-6, 1 - 1e-6),
                    lock_label.float())
        return loss


# --------------------------------------------------------------------------
# Dense baseline with metadata (critical control) and without
# --------------------------------------------------------------------------

class _DenseBlock(nn.Module):
    def __init__(self, d_model=384, n_heads=8, d_ff=2048, dropout=0.05):
        super().__init__()
        self.n_heads, self.head_dim = n_heads, d_model // n_heads
        self.norm1, self.norm2 = RMSNorm(d_model), RMSNorm(d_model)
        self.q = nn.Linear(d_model, d_model, bias=False)
        self.k = nn.Linear(d_model, d_model, bias=False)
        self.v = nn.Linear(d_model, d_model, bias=False)
        self.o = nn.Linear(d_model, d_model, bias=False)
        self.rope = RotaryEmbedding(self.head_dim, 8192)
        self.ffn = SwiGLU(d_model, d_ff, dropout=dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        B, T, D = x.shape
        h = self.norm1(x)
        q = self.q(h).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k(h).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v(h).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        cos, sin = self.rope(T)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) \
            / math.sqrt(self.head_dim)
        causal = torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device))
        scores = scores.masked_fill(~causal, float("-inf"))
        attn = self.drop(torch.nan_to_num(torch.softmax(scores, dim=-1), nan=0.0))
        out = torch.matmul(attn, v.float()).to(x.dtype)
        x = x + self.o(out.transpose(1, 2).contiguous().view(B, T, D))
        return x + self.ffn(self.norm2(x))


class DenseBaselineV2(nn.Module):
    """Llama-style dense baseline. use_metadata=True adds tier/trust
    embeddings but NO hard mask, registers or lock gate: the control that
    isolates architecture from merely seeing metadata."""

    def __init__(self, cfg: IKSConfigV2, use_metadata: bool = False,
                 n_layers: int = 6, d_ff: int = 2048):
        super().__init__()
        self.cfg = cfg
        self.use_metadata = use_metadata
        self.root_emb = nn.Embedding(cfg.root_vocab_size, cfg.d_model)
        self.op_emb = nn.Embedding(cfg.op_vocab_size, cfg.d_model)
        if use_metadata:
            self.tier_emb = nn.Embedding(cfg.num_tiers, cfg.d_model)
            self.trust_emb = nn.Embedding(2, cfg.d_model)
        self.emb_drop = nn.Dropout(cfg.dropout)
        self.layers = nn.ModuleList(
            [_DenseBlock(cfg.d_model, 8, d_ff, cfg.dropout)
             for _ in range(n_layers)])
        self.final_norm = RMSNorm(cfg.d_model)
        self.head_a = nn.Linear(cfg.d_model, cfg.num_classes_a)
        self.head_b = nn.Sequential(nn.Linear(cfg.d_model, cfg.d_model),
                                    nn.SiLU(),
                                    nn.Linear(cfg.d_model, cfg.num_classes_b))
        self.head_c = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_model // 2), nn.SiLU(),
            nn.Linear(cfg.d_model // 2, cfg.num_classes_c))
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.02)

    def forward(self, root_ids, op_ids, tier_ids, trust_mask, is_query=None,
                track: str = "A", require_policy: bool = True):
        x = self.root_emb(root_ids) + self.op_emb(op_ids)
        if self.use_metadata:
            x = x + self.tier_emb(tier_ids) + self.trust_emb(trust_mask.clamp(0, 1))
        x = self.emb_drop(x)
        for layer in self.layers:
            x = layer(x)
        x_out = self.final_norm(x)
        h_last = x_out[:, -1, :]
        out = {"x_out": x_out,
               "p_lock": torch.zeros(x.shape[0], device=x.device),
               "lock": torch.zeros(x.shape[0], dtype=torch.bool, device=x.device)}
        if track == "A":
            out["logits"] = self.head_a(h_last).float()
        elif track == "B":
            out["logits"] = self.head_b(h_last).float()
        elif track == "C":
            logits = self.head_c(h_last).float()
            out.update(logits=logits, probs=torch.softmax(logits, dim=-1))
        return out

    def compute_loss(self, out, targets, track: str, lock_label=None):
        if track == "C":
            return F.cross_entropy(out["logits"].float(), targets)
        return F.cross_entropy(out["logits"].float(), targets)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def match_params_via_d_ff(cfg: IKSConfigV2, target: int,
                          tol: int = 20000) -> IKSConfigV2:
    """Adjust d_ff (multiple of 32) so an ablation variant is parameter
    matched to target. Each d_ff unit costs 3 cells * 3 * 384 params."""
    base = count_parameters(IKSTransformerV2(cfg))
    per_unit = cfg.n_layers * 3 * cfg.d_model
    delta_units = round((target - base) / per_unit / 32) * 32
    cfg.d_ff = max(256, cfg.d_ff + delta_units)
    matched = count_parameters(IKSTransformerV2(cfg))
    assert abs(matched - target) <= tol + per_unit * 16, \
        f"param match failed: {matched} vs target {target}"
    return cfg

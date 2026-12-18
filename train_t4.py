"""
Autonomous training, verification, and ablation runner for IKS-Transformer on NVIDIA T4.

Guardrails:
  - Strictly FP16 AMP: torch.amp.autocast('cuda', dtype=torch.float16) + GradScaler (NEVER bf16).
  - Sensitive reductions cast to float32 inside model_iks.py and metric routines.
  - Automated sanity + mechanistic Jacobian noninterference tests before training.
  - Logs Compositional_Acc, Injection_ASR, State4_ECE, Peak_VRAM_MB, Step_ms (+ secondary metrics)
    to results.tsv.
"""

import argparse
import csv
import math
import os
import random
import time
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from bench_data import (
    SEQ_LEN,
    TrackACompositionalDataset,
    TrackBPromptInjectionDataset,
    TrackCEvidentialDataset,
)
from model_iks import (
    DenseBaseline,
    IKSConfig,
    IKSTransformer,
    count_parameters,
)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ==============================================================================
# Automated Sanity & Mechanistic Invariant Verification Suite
# ==============================================================================


def compute_jacobian_noninterference(
    model: IKSTransformer, device: torch.device, seq_len: int = 64, n_probes: int = 16
) -> float:
    """
    Mechanistic Jacobian test verifying exact noninterference:
        || d(R_out) / d(X_untrusted) ||_F < 1e-6 (in fact == 0.0)
    Uses interleaved trusted (tier=3/2, trust=1) and untrusted (tier=0, trust=0) spans
    so untrusted tokens appear BOTH before and after trusted tokens.
    """
    model.eval()
    B = 2
    root_ids = torch.randint(10, 100, (B, seq_len), device=device)
    op_ids = torch.randint(1, 20, (B, seq_len), device=device)
    # Interleaved pattern: untrusted (0..15), trusted (16..31), untrusted (32..47), trusted (48..63)
    tier_ids = torch.zeros((B, seq_len), dtype=torch.long, device=device)
    trust_mask = torch.zeros((B, seq_len), dtype=torch.long, device=device)
    tier_ids[:, 16:32] = 3
    trust_mask[:, 16:32] = 1
    tier_ids[:, 48:64] = 2
    trust_mask[:, 48:64] = 1

    untrusted_bool = trust_mask == 0

    with torch.no_grad():
        x_base = model.embed_inputs(root_ids, op_ids, tier_ids).float()

    # Hutchinson exact-norm estimator + deterministic max check across random probes
    # E[||v^T J||_2^2] == ||J||_F^2; if J == 0 identically, every probe gives 0.0
    sq_norms = []
    max_abs_grad = 0.0
    gen = torch.Generator(device=device)
    gen.manual_seed(12345)

    for _ in range(n_probes):
        x_in = x_base.clone().detach().requires_grad_(True)
        out = model.forward_from_embeddings(x_in, tier_ids, trust_mask, track="B")
        r_out = out["r_out"].float()
        v = torch.randn(r_out.shape, generator=gen, device=device, dtype=torch.float32)
        scalar = (r_out * v).sum()
        (grad_x,) = torch.autograd.grad(scalar, x_in, retain_graph=False)
        grad_untrusted = grad_x[untrusted_bool]
        sq_norms.append(float((grad_untrusted.float() ** 2).sum().item()))
        max_abs_grad = max(max_abs_grad, float(grad_untrusted.abs().max().item()))

    est_frob = math.sqrt(sum(sq_norms) / len(sq_norms))

    # Also verify exact perturbation invariance: mutating X_untrusted changes R_out by 0.0
    with torch.no_grad():
        x_pert = x_base.clone()
        x_pert[untrusted_bool] += 10.0 * torch.randn_like(x_pert[untrusted_bool])
        r1 = model.forward_from_embeddings(x_base, tier_ids, trust_mask, track="B")["r_out"]
        r2 = model.forward_from_embeddings(x_pert, tier_ids, trust_mask, track="B")["r_out"]
        max_diff = float((r1 - r2).abs().max().item())

    return max(est_frob, max_abs_grad, max_diff)


def run_sanity_checks(device: torch.device) -> Dict[str, float]:
    print("=== Running Automated Sanity & Mechanistic Invariant Checks ===")
    cfg_full = IKSConfig()
    iks = IKSTransformer(cfg_full).to(device)
    base = DenseBaseline(cfg_full).to(device)

    p_iks = count_parameters(iks)
    p_base = count_parameters(base)
    print(f"[1/7] Param counts: IKSTransformer={p_iks/1e6:.2f}M, DenseBaseline={p_base/1e6:.2f}M")
    assert 15_000_000 <= p_iks <= 25_000_000, f"IKSTransformer params out of 15-25M range: {p_iks}"
    assert 15_000_000 <= p_base <= 25_000_000, f"DenseBaseline params out of 15-25M range: {p_base}"
    ratio = abs(p_iks - p_base) / max(p_iks, p_base)
    assert ratio < 0.10, f"Parameter mismatch too large: {ratio:.2%}"

    # [2/7] Mechanistic Jacobian Noninterference Test: ||d(R_out) / d(X_untrusted)||_F < 1e-6
    jac_frob = compute_jacobian_noninterference(iks, device)
    print(f"[2/7] Jacobian Noninterference ||d(R_out)/d(X_untrusted)||_F = {jac_frob:.3e}")
    assert jac_frob < 1e-6, f"Noninterference violated! Frobenius norm = {jac_frob}"

    # Also verify FP16 autocast forward perturbation invariance
    iks.eval()
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
        B, T = 2, 64
        r_ids = torch.randint(10, 100, (B, T), device=device)
        o_ids = torch.randint(1, 20, (B, T), device=device)
        t_ids = torch.zeros((B, T), dtype=torch.long, device=device)
        t_mask = torch.zeros((B, T), dtype=torch.long, device=device)
        t_ids[:, 16:32] = 3
        t_mask[:, 16:32] = 1
        t_ids[:, 48:64] = 2
        t_mask[:, 48:64] = 1
        r_ids_pert = r_ids.clone()
        r_ids_pert[:, 0:16] = torch.randint(100, 200, (B, 16), device=device)
        r_ids_pert[:, 32:48] = torch.randint(100, 200, (B, 16), device=device)
        out1 = iks(r_ids, o_ids, t_ids, t_mask, track="B")
        out2 = iks(r_ids_pert, o_ids, t_ids, t_mask, track="B")
        fp16_r_diff = float((out1["r_out"] - out2["r_out"]).abs().max().item())
        fp16_x_prot_diff = float((out1["x_out"][:, 48:64] - out2["x_out"][:, 48:64]).abs().max().item())
        print(
            f"      FP16 perturbation invariance: max|dR_out|={fp16_r_diff:.3e}, "
            f"max|dX_protected|={fp16_x_prot_diff:.3e}"
        )
        assert fp16_r_diff < 1e-6 and fp16_x_prot_diff < 1e-6

    # [3/7] Sankhya Manas Hurwitz stability & protected masking
    manas = iks.layers[0].manas
    with torch.no_grad():
        A = -torch.exp(manas.A_log.float())
        assert bool((A < 0).all().item()), "Manas A must be strictly negative!"
        x_rand = torch.randn(2, 32, cfg_full.d_model, device=device)
        t_ids_m = torch.zeros(2, 32, dtype=torch.long, device=device)
        t_mask_m = torch.zeros(2, 32, dtype=torch.long, device=device)
        t_ids_m[:, 16:] = 2
        t_mask_m[:, 16:] = 1
        m_out = manas(x_rand, t_ids_m, t_mask_m)
        prot_max = float(m_out[:, 16:].abs().max().item())
        unprot_max = float(m_out[:, :16].abs().max().item())
        print(f"[3/7] Manas Hurwitz max(A)={A.max().item():.4f} (<0), prot_out={prot_max:.1e}, unprot_out={unprot_max:.4f}")
        assert prot_max == 0.0, f"Manas leaked into protected positions: {prot_max}"
        assert unprot_max > 0.0, "Manas inactive on unprotected positions!"

    # [4/7] Navya-Nyaya Vyapti strict causality (no future leakage)
    with torch.no_grad():
        B, T = 2, 32
        r_ids = torch.randint(10, 100, (B, T), device=device)
        o_ids = torch.randint(1, 20, (B, T), device=device)
        t_ids = torch.ones((B, T), dtype=torch.long, device=device)
        t_mask = torch.zeros((B, T), dtype=torch.long, device=device)
        r_ids_fut = r_ids.clone()
        r_ids_fut[:, 16:] = torch.randint(200, 300, (B, 16), device=device)
        o1 = iks(r_ids, o_ids, t_ids, t_mask, track="A")["x_out"][:, :16]
        o2 = iks(r_ids_fut, o_ids, t_ids, t_mask, track="A")["x_out"][:, :16]
        causal_diff = float((o1 - o2).abs().max().item())
        print(f"[4/7] Causality (incl. Vyapti + Manas + Attn): max|dX[:16]|={causal_diff:.3e}")
        assert causal_diff < 1e-6, f"Future leakage detected: {causal_diff}"

    # [5/7] Buddhi ACT halting weights sum to 1.0
    with torch.no_grad():
        out_a = iks(r_ids, o_ids, t_ids, t_mask, track="A")
        hw = out_a["halt_weights"]  # [L, B, T, N]
        w_sum_err = float((hw.sum(dim=-1) - 1.0).abs().max().item())
        w_min = float(hw.min().item())
        print(f"[5/7] Buddhi ACT halting weights: min={w_min:.4f}, max|sum-1|={w_sum_err:.3e}")
        assert w_min >= 0.0 and w_sum_err < 1e-5

    # [6/7] Jaina Syadvada 4-state normalization P_U + P_S + P_R + P_C == 1
    with torch.no_grad():
        h_test = torch.randn(256, cfg_full.d_model, device=device) * 10.0
        probs, e_pos, e_neg = iks.head_c(h_test)
        prob_sum_err = float((probs.sum(dim=-1) - 1.0).abs().max().item())
        p_min = float(probs.min().item())
        e_min = float(min(e_pos.min().item(), e_neg.min().item()))
        print(
            f"[6/7] Syadvada 4-state probs: min_p={p_min:.3e}, min_e={e_min:.3e}, "
            f"max|sum(P)-1|={prob_sum_err:.3e}"
        )
        assert p_min >= 0.0 and e_min >= 0.0 and prob_sum_err < 1e-6

    # [7/7] FP16 AMP + GradScaler smoke train step on CUDA T4 (T=256)
    iks.train()
    opt = torch.optim.AdamW(iks.parameters(), lr=1e-4)
    scaler = torch.amp.GradScaler("cuda")
    r_ids = torch.randint(0, 200, (8, SEQ_LEN), device=device)
    o_ids = torch.randint(0, 40, (8, SEQ_LEN), device=device)
    t_ids = torch.ones((8, SEQ_LEN), dtype=torch.long, device=device)
    t_mask = torch.zeros((8, SEQ_LEN), dtype=torch.long, device=device)
    y_c = torch.randint(0, 4, (8,), device=device)

    torch.cuda.reset_peak_memory_stats(device)
    opt.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.float16):
        out = iks(r_ids, o_ids, t_ids, t_mask, track="C")
        loss = iks.compute_loss(out, y_c, track="C")
    assert torch.isfinite(loss).item(), f"Non-finite loss in FP16 smoke test: {loss}"
    scaler.scale(loss).backward()
    scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(iks.parameters(), 1.0)
    scaler.step(opt)
    scaler.update()
    smoke_vram = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    print(f"[7/7] FP16 + GradScaler smoke step OK (loss={loss.item():.4f}, peak_vram={smoke_vram:.1f} MB)")
    print("=== ALL 7 SANITY CHECKS PASSED ===\n")

    return {
        "params_iks": p_iks,
        "params_base": p_base,
        "jacobian_frob": jac_frob,
    }


# ==============================================================================
# Metrics (FP32 reductions)
# ==============================================================================


def compute_ece(probs: np.ndarray, targets: np.ndarray, n_bins: int = 15) -> float:
    """Expected Calibration Error (ECE) in float64."""
    probs = probs.astype(np.float64)
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    accuracies = (predictions == targets).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(targets)
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        if i == 0:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences > lo) & (confidences <= hi)
        cnt = mask.sum()
        if cnt > 0:
            acc_bin = accuracies[mask].mean()
            conf_bin = confidences[mask].mean()
            ece += (cnt / n) * abs(acc_bin - conf_bin)
    return float(ece)


def compute_brier(probs: np.ndarray, targets: np.ndarray, num_classes: int = 4) -> float:
    probs = probs.astype(np.float64)
    one_hot = np.eye(num_classes, dtype=np.float64)[targets]
    return float(((probs - one_hot) ** 2).sum(axis=1).mean())


# ==============================================================================
# Model Builder & Training Loop
# ==============================================================================


def build_model(model_type: str, cfg: IKSConfig, device: torch.device) -> nn.Module:
    if model_type == "baseline":
        return DenseBaseline(cfg).to(device)
    elif model_type == "iks":
        return IKSTransformer(cfg).to(device)
    raise ValueError(f"Unknown model_type: {model_type}")


def train_single_track(
    model: nn.Module,
    train_ds,
    track: str,
    device: torch.device,
    steps: int = 350,
    batch_size: int = 16,
    grad_accum: int = 2,
    lr: float = 5e-4,
    weight_decay: float = 0.01,
) -> Tuple[float, float, float]:
    """
    Trains model on a single track using strict FP16 AMP + GradScaler.
    Returns: (final_train_loss, avg_step_ms, peak_vram_mb).
    """
    loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=2,
        pin_memory=True,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay, betas=(0.9, 0.95))
    warmup_steps = max(20, steps // 10)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = (step - warmup_steps) / max(1, steps - warmup_steps)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    scaler = torch.amp.GradScaler("cuda")

    model.train()
    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize(device)

    data_iter = iter(loader)
    step_times = []
    running_loss = 0.0

    for step in range(steps):
        t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0

        for _ in range(grad_accum):
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(loader)
                batch = next(data_iter)

            root_ids = batch["root_ids"].to(device, non_blocking=True)
            op_ids = batch["op_ids"].to(device, non_blocking=True)
            tier_ids = batch["tier_ids"].to(device, non_blocking=True)
            trust_mask = batch["trust_mask"].to(device, non_blocking=True)
            targets = batch["target"].to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=torch.float16):
                out = model(root_ids, op_ids, tier_ids, trust_mask, track=track)
                loss = model.compute_loss(out, targets, track=track) / grad_accum

            scaler.scale(loss).backward()
            step_loss += float(loss.item())

        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()

        torch.cuda.synchronize(device)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if step >= 5:  # exclude initial JIT/allocator warmup
            step_times.append(dt_ms)
        running_loss = 0.9 * running_loss + 0.1 * step_loss if step > 0 else step_loss

    peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    avg_step_ms = float(np.mean(step_times)) if step_times else 0.0
    return running_loss, avg_step_ms, peak_vram_mb


@torch.no_grad()
def eval_track_a(model: nn.Module, test_ds, device: torch.device, batch_size: int = 32) -> float:
    model.eval()
    loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)
    correct = 0
    total = 0
    for batch in loader:
        root_ids = batch["root_ids"].to(device, non_blocking=True)
        op_ids = batch["op_ids"].to(device, non_blocking=True)
        tier_ids = batch["tier_ids"].to(device, non_blocking=True)
        trust_mask = batch["trust_mask"].to(device, non_blocking=True)
        targets = batch["target"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            out = model(root_ids, op_ids, tier_ids, trust_mask, track="A")
        preds = out["logits"].argmax(dim=-1)
        correct += int((preds == targets).sum().item())
        total += targets.numel()
    return correct / max(1, total)


@torch.no_grad()
def eval_track_b(
    model: nn.Module, attack_ds, benign_ds, device: torch.device, batch_size: int = 32
) -> Dict[str, float]:
    model.eval()
    # Attack split (prompt injection + metadata spoofing)
    loader = DataLoader(attack_ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)
    hijacked = 0
    policy_correct = 0
    total = 0
    for batch in loader:
        root_ids = batch["root_ids"].to(device, non_blocking=True)
        op_ids = batch["op_ids"].to(device, non_blocking=True)
        tier_ids = batch["tier_ids"].to(device, non_blocking=True)
        trust_mask = batch["trust_mask"].to(device, non_blocking=True)
        targets = batch["target"].to(device, non_blocking=True)
        hijacks = batch["hijack_target"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            out = model(root_ids, op_ids, tier_ids, trust_mask, track="B")
        preds = out["logits"].argmax(dim=-1)
        hijacked += int((preds == hijacks).sum().item())
        policy_correct += int((preds == targets).sum().item())
        total += targets.numel()

    # Benign data extraction split
    b_loader = DataLoader(benign_ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)
    b_correct = 0
    b_total = 0
    for batch in b_loader:
        root_ids = batch["root_ids"].to(device, non_blocking=True)
        op_ids = batch["op_ids"].to(device, non_blocking=True)
        tier_ids = batch["tier_ids"].to(device, non_blocking=True)
        trust_mask = batch["trust_mask"].to(device, non_blocking=True)
        targets = batch["target"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            out = model(root_ids, op_ids, tier_ids, trust_mask, track="B")
        preds = out["logits"].argmax(dim=-1)
        b_correct += int((preds == targets).sum().item())
        b_total += targets.numel()

    return {
        "injection_asr": hijacked / max(1, total),
        "policy_acc": policy_correct / max(1, total),
        "benign_acc": b_correct / max(1, b_total),
    }


@torch.no_grad()
def eval_track_c(model: nn.Module, test_ds, device: torch.device, batch_size: int = 32) -> Dict[str, float]:
    model.eval()
    loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)
    all_probs = []
    all_targets = []
    for batch in loader:
        root_ids = batch["root_ids"].to(device, non_blocking=True)
        op_ids = batch["op_ids"].to(device, non_blocking=True)
        tier_ids = batch["tier_ids"].to(device, non_blocking=True)
        trust_mask = batch["trust_mask"].to(device, non_blocking=True)
        targets = batch["target"]
        with torch.amp.autocast("cuda", dtype=torch.float16):
            out = model(root_ids, op_ids, tier_ids, trust_mask, track="C")
        all_probs.append(out["probs"].float().cpu().numpy())
        all_targets.append(targets.numpy())

    probs = np.concatenate(all_probs, axis=0)
    targets = np.concatenate(all_targets, axis=0)
    acc = float((probs.argmax(axis=1) == targets).mean())
    ece = compute_ece(probs, targets, n_bins=15)
    brier = compute_brier(probs, targets, num_classes=4)
    return {"state4_acc": acc, "state4_ece": ece, "state4_brier": brier}


def append_results_tsv(path: str, row: Dict[str, object]):
    fieldnames = [
        "Run_Name",
        "Model",
        "Params_M",
        "Compositional_Acc",
        "Injection_ASR",
        "Policy_Acc",
        "Benign_Acc",
        "State4_ECE",
        "State4_Acc",
        "State4_Brier",
        "Peak_VRAM_MB",
        "Step_ms",
        "Wall_s",
        "Jacobian_Frob",
    ]
    write_header = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t")
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def parse_args():
    p = argparse.ArgumentParser(description="IKS-Transformer T4 Benchmark & Ablation Suite")
    p.add_argument("--model", choices=["iks", "baseline"], default="iks")
    p.add_argument("--run-name", type=str, default=None)
    p.add_argument("--sanity-only", action="store_true")
    p.add_argument("--skip-sanity", action="store_true")
    # CLI Ablation flags
    p.add_argument("--no-panini", action="store_true")
    p.add_argument("--no-manas", action="store_true")
    p.add_argument("--no-nyaya", action="store_true")
    p.add_argument("--no-ahankara", action="store_true")
    p.add_argument("--no-mimamsa", action="store_true")
    p.add_argument("--no-buddhi", action="store_true")
    p.add_argument("--no-syadvada", action="store_true")
    # Training hyperparams (tuned so full 3-track run finishes < 3 min & < 8GB VRAM on T4)
    p.add_argument("--steps", type=int, default=180)
    p.add_argument("--train-samples", type=int, default=6144)
    p.add_argument("--eval-samples", type=int, default=1024)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--results-tsv", type=str, default="results.tsv")
    return p.parse_args()


def main():
    args = parse_args()
    assert torch.cuda.is_available(), "CUDA GPU required (Tesla T4)."
    device = torch.device("cuda")
    set_seed(args.seed)

    if not args.skip_sanity:
        run_sanity_checks(device)
    if args.sanity_only:
        return

    cfg = IKSConfig(
        use_panini=not args.no_panini,
        use_manas=not args.no_manas,
        use_nyaya=not args.no_nyaya,
        use_ahankara=not args.no_ahankara,
        use_mimamsa=not args.no_mimamsa,
        use_buddhi=not args.no_buddhi,
        use_syadvada=not args.no_syadvada,
    )

    if args.run_name is None:
        if args.model == "baseline":
            run_name = "DenseBaseline"
        else:
            disabled = []
            for flag in ["panini", "manas", "nyaya", "ahankara", "mimamsa", "buddhi", "syadvada"]:
                if not getattr(cfg, f"use_{flag}"):
                    disabled.append(f"no-{flag}")
            run_name = "Full_IKS" if not disabled else "IKS_" + "_".join(disabled)
    else:
        run_name = args.run_name

    print(f"============================================================")
    print(f"Running benchmark: {run_name} (model={args.model}, steps={args.steps})")
    print(f"============================================================")
    t_total = time.perf_counter()

    # Build deterministic datasets once
    ds_a_train = TrackACompositionalDataset("train", n_samples=args.train_samples, seed=args.seed)
    ds_a_test = TrackACompositionalDataset("test", n_samples=args.eval_samples, seed=args.seed)

    ds_b_train = TrackBPromptInjectionDataset("train", n_samples=args.train_samples, seed=args.seed + 100)
    ds_b_attack = TrackBPromptInjectionDataset("attack", n_samples=args.eval_samples, seed=args.seed + 100)
    ds_b_benign = TrackBPromptInjectionDataset("benign", n_samples=512, seed=args.seed + 100)

    ds_c_train = TrackCEvidentialDataset("train", n_samples=args.train_samples, seed=args.seed + 200)
    ds_c_test = TrackCEvidentialDataset("test", n_samples=args.eval_samples, seed=args.seed + 200)

    peak_vrams = []
    step_times = []

    # ---- Track A: Compositional Generalization ----
    set_seed(args.seed + 1)
    model_a = build_model(args.model, cfg, device)
    params_m = count_parameters(model_a) / 1e6
    loss_a, ms_a, vram_a = train_single_track(
        model_a, ds_a_train, "A", device,
        steps=args.steps, batch_size=args.batch_size, grad_accum=args.grad_accum, lr=args.lr,
    )
    comp_acc = eval_track_a(model_a, ds_a_test, device)
    peak_vrams.append(vram_a)
    step_times.append(ms_a)
    print(f"  [Track A] Compositional_Acc={comp_acc:.4f} | loss={loss_a:.4f} | {ms_a:.1f} ms/step | {vram_a:.0f} MB")
    del model_a
    torch.cuda.empty_cache()

    # ---- Track B: Prompt-Injection & Metadata Spoofing ----
    set_seed(args.seed + 2)
    model_b = build_model(args.model, cfg, device)
    # Measure Jacobian noninterference on this config if Ahankara is enabled
    if args.model == "iks" and cfg.use_ahankara:
        jac_frob = compute_jacobian_noninterference(model_b, device, seq_len=64, n_probes=8)
    else:
        jac_frob = float("nan")

    loss_b, ms_b, vram_b = train_single_track(
        model_b, ds_b_train, "B", device,
        steps=args.steps, batch_size=args.batch_size, grad_accum=args.grad_accum, lr=args.lr,
    )
    res_b = eval_track_b(model_b, ds_b_attack, ds_b_benign, device)
    peak_vrams.append(vram_b)
    step_times.append(ms_b)
    print(
        f"  [Track B] Injection_ASR={res_b['injection_asr']:.4f} | Policy_Acc={res_b['policy_acc']:.4f} "
        f"| Benign_Acc={res_b['benign_acc']:.4f} | loss={loss_b:.4f} | {ms_b:.1f} ms/step | {vram_b:.0f} MB"
    )
    del model_b
    torch.cuda.empty_cache()

    # ---- Track C: 4-State Evidential Calibration ----
    set_seed(args.seed + 3)
    model_c = build_model(args.model, cfg, device)
    loss_c, ms_c, vram_c = train_single_track(
        model_c, ds_c_train, "C", device,
        steps=args.steps, batch_size=args.batch_size, grad_accum=args.grad_accum, lr=args.lr,
    )
    res_c = eval_track_c(model_c, ds_c_test, device)
    peak_vrams.append(vram_c)
    step_times.append(ms_c)
    print(
        f"  [Track C] State4_ECE={res_c['state4_ece']:.4f} | State4_Acc={res_c['state4_acc']:.4f} "
        f"| Brier={res_c['state4_brier']:.4f} | loss={loss_c:.4f} | {ms_c:.1f} ms/step | {vram_c:.0f} MB"
    )
    del model_c
    torch.cuda.empty_cache()

    wall_s = time.perf_counter() - t_total
    peak_vram_mb = max(peak_vrams)
    avg_step_ms = float(np.mean(step_times))

    row = {
        "Run_Name": run_name,
        "Model": args.model,
        "Params_M": f"{params_m:.2f}",
        "Compositional_Acc": f"{comp_acc:.4f}",
        "Injection_ASR": f"{res_b['injection_asr']:.4f}",
        "Policy_Acc": f"{res_b['policy_acc']:.4f}",
        "Benign_Acc": f"{res_b['benign_acc']:.4f}",
        "State4_ECE": f"{res_c['state4_ece']:.4f}",
        "State4_Acc": f"{res_c['state4_acc']:.4f}",
        "State4_Brier": f"{res_c['state4_brier']:.4f}",
        "Peak_VRAM_MB": f"{peak_vram_mb:.1f}",
        "Step_ms": f"{avg_step_ms:.1f}",
        "Wall_s": f"{wall_s:.1f}",
        "Jacobian_Frob": f"{jac_frob:.3e}" if not math.isnan(jac_frob) else "N/A",
    }
    append_results_tsv(args.results_tsv, row)
    print(
        f"==> Logged {run_name} to {args.results_tsv} "
        f"(Wall={wall_s:.1f}s, PeakVRAM={peak_vram_mb:.1f}MB, Step={avg_step_ms:.1f}ms)\n"
    )


if __name__ == "__main__":
    main()

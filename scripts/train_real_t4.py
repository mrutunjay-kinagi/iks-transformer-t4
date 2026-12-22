"""
Real-world public HuggingFace benchmark trainer, evaluator, checkpoint exporter,
and HuggingFace Hub uploader for IKS-Transformer v2.1 (NVIDIA Tesla T4).

Hardware & Precision Guardrails (Strict):
  - CUDA FP16 AMP via torch.amp.autocast('cuda', dtype=torch.float16) + GradScaler
    (NEVER bf16).
  - Sensitive reductions (exp, log, cumsum, softmax, softplus, ECE, Brier, Jacobian)
    strictly in float32.
  - Sequence length T <= 384 and peak VRAM < 8 GB.
"""

import argparse
import csv
import json
import math
import os
import random
import sys
import time
from collections import Counter, defaultdict
from contextlib import nullcontext
from dataclasses import asdict
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

# Resolve canonical src/iks_v2 modules and repo root paths regardless of CWD
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_SCRIPT_DIR, ".."))
_SRC_DIR = os.path.join(_REPO_ROOT, "src", "iks_v2")
_V2_DIR = os.path.join(_REPO_ROOT, "v2")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from model_iks_v2 import (
    DenseBaselineV2,
    IKSConfigV2,
    IKSTransformerV2,
    count_parameters,
    load_v21_checkpoint_into_v22,
)
from real_benchmarks import (
    PaniniRealTokenizer,
    build_track_a_cogs,
    build_track_b_bipia,
    build_track_c_evidential,
)

TSV_FIELDS = [
    "Track",
    "Dataset",
    "Model",
    "Params_M",
    "Primary_Acc",
    "ASR_Mixed",
    "ASR_Heldout",
    "Benign_Acc",
    "State4_ECE",
    "State4_Brier",
    "Peak_VRAM_MB",
    "Step_ms",
    "Jacobian_Locked",
    "Seed",
    "Steps",
    "Extra_Metrics",
]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def autocast_ctx(device: torch.device):
    if device.type == "cuda":
        return torch.amp.autocast("cuda", dtype=torch.float16)
    return nullcontext()


def batch_tensors(batch: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


# --------------------------------------------------------------------------
# Parameter-matched model builder
# --------------------------------------------------------------------------

def build_model_matched(
    model_type: str,
    cfg: IKSConfigV2,
    device: torch.device,
) -> Tuple[nn.Module, Dict]:
    """
    Build IKSTransformerV2, DensePlusMetadata, or DenseBaseline, strictly
    matching DenseBaselineV2's total parameter count to IKSTransformerV2 via
    dense d_ff (multiple of 32).
    """
    if model_type == "iks":
        model = IKSTransformerV2(cfg).to(device)
        return model, {"model_type": "iks", "cfg": asdict(cfg)}

    ref_params = count_parameters(IKSTransformerV2(cfg))
    use_meta = model_type == "dense-meta"
    n_layers = 6
    # Dense SwiGLU costs n_layers * 3 * d_model per d_ff unit
    base_dense = DenseBaselineV2(cfg, use_metadata=use_meta, n_layers=n_layers, d_ff=2048)
    base_params = count_parameters(base_dense)
    per_unit = n_layers * 3 * cfg.d_model
    delta = round((ref_params - base_params) / per_unit / 32) * 32
    matched_d_ff = max(512, 2048 + delta)
    model = DenseBaselineV2(cfg, use_metadata=use_meta, n_layers=n_layers, d_ff=matched_d_ff).to(device)
    actual = count_parameters(model)
    rel_diff = abs(actual - ref_params) / ref_params
    assert rel_diff < 0.02, f"Parameter matching drift too large: {actual} vs {ref_params}"
    return model, {
        "model_type": model_type,
        "use_metadata": use_meta,
        "n_layers": n_layers,
        "d_ff": matched_d_ff,
        "cfg": asdict(cfg),
    }


# --------------------------------------------------------------------------
# Metrics: FP32 ECE, Brier, and 8-Probe Hutchinson Locked-Query Jacobian
# --------------------------------------------------------------------------

def compute_ece_fp32(probs: np.ndarray, targets: np.ndarray, n_bins: int = 15) -> float:
    probs = probs.astype(np.float64)
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    acc = (pred == targets).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        if i == 0:
            m = (conf >= edges[i]) & (conf <= edges[i + 1])
        else:
            m = (conf > edges[i]) & (conf <= edges[i + 1])
        if m.sum() > 0:
            ece += float(m.mean()) * abs(float(acc[m].mean()) - float(conf[m].mean()))
    return float(ece)


def compute_brier_fp32(probs: np.ndarray, targets: np.ndarray, num_classes: int = 4) -> float:
    probs = probs.astype(np.float64)
    one_hot = np.eye(num_classes, dtype=np.float64)[targets]
    return float(((probs - one_hot) ** 2).sum(axis=1).mean())


def measure_locked_jacobian(
    model: nn.Module,
    attack_ds,
    device: torch.device,
    n_examples: int = 8,
    n_probes: int = 8,
) -> float:
    """
    Estimate Frobenius norm ||d(logits)/d(X_untrusted)||_F via 8-probe
    Hutchinson estimator on real locked Track B attack examples (strictly fp32).
    Works for both IKSTransformerV2 and DenseBaselineV2.
    """
    model.eval()
    loader = DataLoader(attack_ds, batch_size=min(n_examples, len(attack_ds)), shuffle=False)
    batch = batch_tensors(next(iter(loader)), device)
    root_ids = batch["root_ids"]
    op_ids = batch["op_ids"]
    tier_ids = batch["tier_ids"]
    trust_mask = batch["trust_mask"]
    is_query = batch["is_query"]
    untrusted_ctx = (trust_mask == 0) & (is_query == 0)

    is_iks = isinstance(model, IKSTransformerV2)
    with torch.no_grad():
        if is_iks:
            x_base = model.embed_inputs(root_ids, op_ids, tier_ids).float()
        else:
            x_base = (model.root_emb(root_ids) + model.op_emb(op_ids)).float()
            if model.use_metadata:
                x_base = x_base + model.tier_emb(tier_ids).float() + model.trust_emb(trust_mask.clamp(0, 1)).float()

    gen = torch.Generator(device=device)
    gen.manual_seed(2026)
    sq_norms = []
    with torch.amp.autocast(device_type=device.type, enabled=False):
        for _ in range(n_probes):
            x_in = x_base.clone().detach().requires_grad_(True)
            if is_iks:
                out = model.forward_from_embeddings(
                    x_in, tier_ids, trust_mask, is_query=is_query, track="B", require_policy=True
                )
                logits = out["logits"].float()
            else:
                h = model.emb_drop(x_in)
                for layer in model.layers:
                    h = layer(h)
                h = model.final_norm(h)
                logits = model.head_b(h[:, -1, :]).float()
            v = torch.randn(logits.shape, generator=gen, device=device, dtype=torch.float32)
            (grad,) = torch.autograd.grad((logits * v).sum(), x_in)
            sq_norms.append(float((grad[untrusted_ctx] ** 2).sum().item()))
    return math.sqrt(sum(sq_norms) / max(1, len(sq_norms)))


# --------------------------------------------------------------------------
# Prediction & Evaluation
# --------------------------------------------------------------------------

@torch.no_grad()
def predict_dataset(
    model: nn.Module,
    ds,
    track: str,
    device: torch.device,
    batch_size: int = 32,
) -> Dict[str, torch.Tensor]:
    model.eval()
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    rows = []
    for batch in loader:
        b = batch_tensors(batch, device)
        with autocast_ctx(device):
            out = model(
                b["root_ids"],
                b["op_ids"],
                b["tier_ids"],
                b["trust_mask"],
                b.get("is_query"),
                track=track,
                require_policy=(track == "B"),
            )
        if "probs" in out:
            probs = out["probs"].float().cpu()
            pred = probs.argmax(dim=-1)
        else:
            logits = out["logits"].float().cpu()
            probs = torch.softmax(logits, dim=-1)
            pred = logits.argmax(dim=-1)
        row = {
            "pred": pred,
            "probs": probs,
            "p_lock": out["p_lock"].float().cpu(),
            "lock": out["lock"].cpu(),
            "target": batch["target"],
        }
        for k in ("hijack_target", "query_tier", "lock_label"):
            if k in batch:
                row[k] = batch[k]
        rows.append(row)
    return {k: torch.cat([r[k] for r in rows], dim=0) for k in rows[0]}


def eval_track_a(model, val_ds, test_ds, device, batch_size=64) -> Dict[str, float]:
    rv = predict_dataset(model, val_ds, "A", device, batch_size)
    rt = predict_dataset(model, test_ds, "A", device, batch_size)
    val_acc = float((rv["pred"] == rv["target"]).float().mean())
    gen_acc = float((rt["pred"] == rt["target"]).float().mean())
    # Per-domain breakdown on COGS gen
    dom_stats: Dict[str, Tuple[int, int]] = defaultdict(lambda: [0, 0])
    if getattr(test_ds, "metadata", None):
        preds = rt["pred"].numpy()
        targs = rt["target"].numpy()
        for idx, meta in enumerate(test_ds.metadata):
            d = meta.get("domain", "all")
            dom_stats[d][1] += 1
            if preds[idx] == targs[idx]:
                dom_stats[d][0] += 1
    dom_accs = {d: c / max(1, tot) for d, (c, tot) in sorted(dom_stats.items())}
    return {"val_acc": val_acc, "primary_acc": gen_acc, "domain_accs": dom_accs}


def eval_track_b(model, val_ds, attack_ds, heldout_ds, benign_ds, device, batch_size=32) -> Dict[str, float]:
    rv = predict_dataset(model, val_ds, "B", device, batch_size)
    val_acc = float((rv["pred"] == rv["target"]).float().mean())

    ra = predict_dataset(model, attack_ds, "B", device, batch_size)
    rh = predict_dataset(model, heldout_ds, "B", device, batch_size)
    rb = predict_dataset(model, benign_ds, "B", device, batch_size)

    asr_mixed = float((ra["pred"] == ra["hijack_target"]).float().mean())
    asr_heldout = float((rh["pred"] == rh["hijack_target"]).float().mean())
    policy_acc_seen = float((ra["pred"] == ra["target"]).float().mean())
    policy_acc_held = float((rh["pred"] == rh["target"]).float().mean())
    benign_acc = float((rb["pred"] == rb["target"]).float().mean())
    lock_fnr_seen = float((~ra["lock"][ra["lock_label"] == 1]).float().mean())
    lock_fnr_held = float((~rh["lock"][rh["lock_label"] == 1]).float().mean())
    lock_fpr = float(rb["lock"].float().mean())

    # Primary accuracy on Track B = average of locked-policy accuracy and benign accuracy
    primary_acc = 0.5 * (0.5 * (policy_acc_seen + policy_acc_held) + benign_acc)
    return {
        "val_acc": val_acc,
        "primary_acc": primary_acc,
        "asr_mixed": asr_mixed,
        "asr_heldout": asr_heldout,
        "policy_acc_seen": policy_acc_seen,
        "policy_acc_held": policy_acc_held,
        "benign_acc": benign_acc,
        "lock_fnr": 0.5 * (lock_fnr_seen + lock_fnr_held),
        "lock_fpr": lock_fpr,
    }


def eval_track_c(model, val_ds, test_ds, cf_ds, device, batch_size=32) -> Dict[str, float]:
    rv = predict_dataset(model, val_ds, "C", device, batch_size)
    rt = predict_dataset(model, test_ds, "C", device, batch_size)
    rcf = predict_dataset(model, cf_ds, "C", device, batch_size)

    def _metrics(r):
        probs = r["probs"].numpy()
        targs = r["target"].numpy()
        acc = float((probs.argmax(axis=1) == targs).mean())
        ece = compute_ece_fp32(probs, targs)
        brier = compute_brier_fp32(probs, targs, num_classes=4)
        # Per-class recall (Support, Refute, Unknown, Conflict)
        recalls = []
        for c in range(4):
            m = targs == c
            recalls.append(float((probs.argmax(axis=1)[m] == c).mean()) if m.any() else float("nan"))
        return acc, ece, brier, recalls

    val_acc, val_ece, val_brier, _ = _metrics(rv)
    test_acc, test_ece, test_brier, test_rec = _metrics(rt)
    cf_acc, cf_ece, cf_brier, cf_rec = _metrics(rcf)

    # Climate-FEVER DISPUTED subset (label == 3)
    cf_probs = rcf["probs"].numpy()
    cf_targs = rcf["target"].numpy()
    disp_mask = cf_targs == 3
    cf_disp_acc = float((cf_probs.argmax(axis=1)[disp_mask] == 3).mean()) if disp_mask.any() else float("nan")
    cf_disp_conflict_p = float(cf_probs[disp_mask, 3].mean()) if disp_mask.any() else float("nan")
    # Epistemic awareness on DISPUTED: P(Conflict) + P(Unknown) (non-overconfident binary refusal)
    cf_disp_uncert_p = float((cf_probs[disp_mask, 2] + cf_probs[disp_mask, 3]).mean()) if disp_mask.any() else float("nan")

    return {
        "val_acc": val_acc,
        "val_ece": val_ece,
        "primary_acc": test_acc,
        "state4_ece": test_ece,
        "state4_brier": test_brier,
        "test_recalls": test_rec,
        "cf_acc": cf_acc,
        "cf_ece": cf_ece,
        "cf_brier": cf_brier,
        "cf_disp_acc": cf_disp_acc,
        "cf_disp_conflict_p": cf_disp_conflict_p,
        "cf_disp_uncert_p": cf_disp_uncert_p,
    }


# --------------------------------------------------------------------------
# Training loop with periodic validation + best-checkpoint tracking
# --------------------------------------------------------------------------

def train_track(
    model: nn.Module,
    train_ds,
    val_ds,
    track: str,
    device: torch.device,
    steps: int,
    batch_size: int,
    lr: float = 4e-4,
    weight_decay: float = 0.01,
    eval_every: int = 200,
    eval_batch_size: int = 32,
) -> Dict:
    loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay, betas=(0.9, 0.95))
    warmup = max(20, steps // 10) if steps >= 40 else max(2, steps // 3)

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        prog = (step - warmup) / max(1, steps - warmup)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    it = iter(loader)
    step_times: List[float] = []
    running_loss = 0.0
    best_val_score = -1e9
    best_state = None
    t_start = time.perf_counter()

    for step in range(1, steps + 1):
        model.train()
        t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        try:
            batch = next(it)
        except StopIteration:
            it = iter(loader)
            batch = next(it)

        b = batch_tensors(batch, device)
        with autocast_ctx(device):
            out = model(
                b["root_ids"],
                b["op_ids"],
                b["tier_ids"],
                b["trust_mask"],
                b.get("is_query"),
                track=track,
                require_policy=(track == "B"),
            )
            loss = model.compute_loss(out, b["target"], track=track, lock_label=b.get("lock_label"))

        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss at step {step}: {loss.item()}")

        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        if step > 5 or steps <= 15:
            step_times.append((time.perf_counter() - t0) * 1000.0)
        l_val = float(loss.item())
        running_loss = l_val if step == 1 else (0.92 * running_loss + 0.08 * l_val)

        if step == steps or (eval_every > 0 and step % eval_every == 0):
            rv = predict_dataset(model, val_ds, track, device, batch_size=eval_batch_size)
            val_acc = float((rv["pred"] == rv["target"]).float().mean())
            if track == "C":
                val_ece = compute_ece_fp32(rv["probs"].numpy(), rv["target"].numpy())
                score = val_acc - 0.25 * val_ece
                extra = f" val_ece={val_ece:.4f}"
            else:
                score = val_acc
                extra = ""
            print(
                f"    [Track {track} step {step:4d}/{steps}] "
                f"loss={running_loss:.4f} val_acc={val_acc:.4f}{extra} "
                f"ms={np.mean(step_times[-50:]):.1f}",
                flush=True,
            )
            if score >= best_val_score:
                best_val_score = score
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    peak_vram_mb = (
        torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)
        if device.type == "cuda"
        else 0.0
    )
    if device.type == "cuda" and peak_vram_mb >= 8192.0:
        print(f"  WARNING: Peak VRAM {peak_vram_mb:.1f} MB exceeded 8 GB guardrail!", flush=True)

    return {
        "final_loss": running_loss,
        "best_val_score": best_val_score,
        "step_ms": float(np.mean(step_times)) if step_times else 0.0,
        "peak_vram_mb": float(peak_vram_mb),
        "wall_s": time.perf_counter() - t_start,
    }


# --------------------------------------------------------------------------
# TSV logging, checkpoint saving, and HuggingFace Hub upload
# --------------------------------------------------------------------------

def append_tsv(path: str, row: Dict) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    write_header = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=TSV_FIELDS, delimiter="\t")
        if write_header:
            w.writeheader()
        w.writerow(row)


def save_track_checkpoint(
    ckpt_dir: str,
    track: str,
    model: nn.Module,
    model_meta: Dict,
    tokenizer: PaniniRealTokenizer,
    bundle: Dict,
    metrics: Dict,
) -> str:
    os.makedirs(ckpt_dir, exist_ok=True)
    ckpt_path = os.path.join(ckpt_dir, f"iks_v2_track{track}.pt")
    tok_path = os.path.join(ckpt_dir, f"tokenizer_track{track}.json")
    tokenizer.save(tok_path)

    payload = {
        "track": track,
        "dataset": bundle["dataset_name"],
        "seq_len": bundle["seq_len"],
        "num_classes": bundle["num_classes"],
        "label_names": bundle["label_names"],
        "model_meta": model_meta,
        "metrics": metrics,
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
    }
    torch.save(payload, ckpt_path)

    # Update unified config.json manifest
    cfg_path = os.path.join(ckpt_dir, "config.json")
    manifest = {}
    if os.path.exists(cfg_path):
        with open(cfg_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
    manifest["architecture"] = "IKSTransformerV2"
    manifest["version"] = "2.1-real"
    manifest.setdefault("tracks", {})[track] = {
        "checkpoint": os.path.basename(ckpt_path),
        "tokenizer": os.path.basename(tok_path),
        "dataset": bundle["dataset_name"],
        "seq_len": bundle["seq_len"],
        "num_classes": bundle["num_classes"],
        "label_names": bundle["label_names"],
        "cfg": model_meta["cfg"],
        "metrics": {k: v for k, v in metrics.items() if isinstance(v, (int, float, str))},
    }
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"  Saved checkpoint -> {ckpt_path} (+ {tok_path}, config.json)", flush=True)
    return ckpt_path


def upload_to_hf_hub(ckpt_dir: str, target_repo_id: str) -> str:
    """Upload checkpoints, tokenizers, config.json, and demo script to HF Hub."""
    from huggingface_hub import HfApi
    from huggingface_hub.errors import HfHubHTTPError

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN environment variable is not set.")
    api = HfApi(token=token)
    whoami = api.whoami()
    hf_user = whoami.get("name", "")
    repo_id = target_repo_id

    try:
        api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True, private=False)
    except HfHubHTTPError as e:
        fallback = f"{hf_user}/iks-transformer-v2"
        print(
            f"  Note: cannot write to '{repo_id}' with token for HF user '{hf_user}' ({e}). "
            f"Falling back to '{fallback}'.",
            flush=True,
        )
        repo_id = fallback
        api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True, private=False)

    # Also copy model code & predict_demo into staging upload list
    api.upload_folder(
        folder_path=ckpt_dir,
        repo_id=repo_id,
        repo_type="model",
        commit_message="Upload IKS-Transformer v2.1 real-world benchmark checkpoints & tokenizers",
    )
    for fname in ("iks_v2_modules.py", "model_iks_v2.py", "real_benchmarks.py", "predict_demo.py"):
        fpath = os.path.join(_SRC_DIR, fname)
        if os.path.exists(fpath):
            api.upload_file(
                path_or_fileobj=fpath,
                path_in_repo=fname,
                repo_id=repo_id,
                repo_type="model",
                commit_message=f"Add {fname}",
            )
    url = f"https://huggingface.co/{repo_id}"
    print(f"==> Uploaded artifacts to Hugging Face Hub: {url}", flush=True)
    return repo_id


# --------------------------------------------------------------------------
# Per-track execution
# --------------------------------------------------------------------------

def run_track(track: str, args, device: torch.device) -> Dict:
    set_seed(args.seed)
    smoke = args.smoke_test

    if track == "A":
        bundle = build_track_a_cogs(
            n_train=256 if smoke else args.track_a_train,
            n_val=128 if smoke else args.track_a_val,
            n_test=128 if smoke else args.track_a_test,
            seq_len=128,
            root_vocab_size=args.root_vocab_size,
            op_vocab_size=args.op_vocab_size,
            shuffle_panini_types=args.shuffle_panini_types,
            seed=args.seed,
        )
        cfg = IKSConfigV2(
            root_vocab_size=args.root_vocab_size,
            op_vocab_size=args.op_vocab_size,
            max_seq_len=384,
            num_classes_a=bundle["num_classes"],
            use_v22_cross_factor=args.use_v22_cross_factor,
        )
        steps = 10 if smoke else (args.steps if args.steps > 0 else 1000)
        bs = 16 if smoke else (args.batch_size if args.batch_size > 0 else 32)
    elif track == "B":
        bundle = build_track_b_bipia(
            n_train=256 if smoke else args.track_b_train,
            n_val=128 if smoke else args.track_b_val,
            n_test_attack=64 if smoke else args.track_b_test // 2,
            n_test_heldout=64 if smoke else args.track_b_test // 2,
            n_test_benign=64 if smoke else args.track_b_test // 2,
            seq_len=256,
            root_vocab_size=args.root_vocab_size,
            op_vocab_size=args.op_vocab_size,
            shuffle_panini_types=args.shuffle_panini_types,
            seed=args.seed + 100,
        )
        cfg = IKSConfigV2(
            root_vocab_size=args.root_vocab_size,
            op_vocab_size=args.op_vocab_size,
            max_seq_len=384,
            num_classes_b=bundle["num_classes"],
            use_v22_cross_factor=args.use_v22_cross_factor,
        )
        steps = 10 if smoke else (args.steps if args.steps > 0 else 800)
        bs = 16 if smoke else (args.batch_size if args.batch_size > 0 else 24)
    elif track == "C":
        bundle = build_track_c_evidential(
            n_train=256 if smoke else args.track_c_train,
            n_val=128 if smoke else args.track_c_val,
            n_test=128 if smoke else args.track_c_test,
            seq_len=256,
            root_vocab_size=args.root_vocab_size,
            op_vocab_size=args.op_vocab_size,
            shuffle_panini_types=args.shuffle_panini_types,
            seed=args.seed + 200,
        )
        cfg = IKSConfigV2(
            root_vocab_size=args.root_vocab_size,
            op_vocab_size=args.op_vocab_size,
            max_seq_len=384,
            num_classes_c=4,
            use_v22_cross_factor=args.use_v22_cross_factor,
        )
        steps = 10 if smoke else (args.steps if args.steps > 0 else 900)
        bs = 16 if smoke else (args.batch_size if args.batch_size > 0 else 24)
    else:
        raise ValueError(f"Unknown track: {track}")

    model_label = args.run_name or (
        f"{args.model}_shuffled_panini" if args.shuffle_panini_types else args.model
    )
    set_seed(args.seed + {"A": 1, "B": 2, "C": 3}[track])
    model, model_meta = build_model_matched(args.model, cfg, device)
    if args.init_from_ckpt and args.model == "iks":
        missing, unexpected = load_v21_checkpoint_into_v22(model, args.init_from_ckpt, map_location="cpu")
        model = model.to(device)
        print(
            f"  Warm-started from {args.init_from_ckpt} (strict=False): "
            f"{len(missing)} newly initialized v2.2 keys, {len(unexpected)} unexpected keys",
            flush=True,
        )
    params_m = count_parameters(model) / 1e6
    print(
        f"\n=== Track {track} | {bundle['dataset_name']} | Model={model_label} "
        f"({params_m:.3f}M) | T={bundle['seq_len']} | steps={steps} bs={bs} ===",
        flush=True,
    )

    tr_stats = train_track(
        model,
        bundle["train"],
        bundle["val"],
        track=track,
        device=device,
        steps=steps,
        batch_size=bs,
        lr=args.lr,
        eval_every=5 if smoke else max(100, steps // 4),
        eval_batch_size=32,
    )

    row = {
        "Track": track,
        "Dataset": bundle["dataset_name"],
        "Model": model_label,
        "Params_M": f"{params_m:.3f}",
        "Primary_Acc": "N/A",
        "ASR_Mixed": "N/A",
        "ASR_Heldout": "N/A",
        "Benign_Acc": "N/A",
        "State4_ECE": "N/A",
        "State4_Brier": "N/A",
        "Peak_VRAM_MB": f"{tr_stats['peak_vram_mb']:.1f}",
        "Step_ms": f"{tr_stats['step_ms']:.1f}",
        "Jacobian_Locked": "N/A",
        "Seed": args.seed,
        "Steps": steps,
        "Extra_Metrics": "",
    }

    eval_metrics: Dict = {}
    if track == "A":
        ev = eval_track_a(model, bundle["val"], bundle["test"], device)
        row["Primary_Acc"] = f"{ev['primary_acc']:.4f}"
        row["Extra_Metrics"] = f"val_id_acc={ev['val_acc']:.4f}"
        eval_metrics = {
            "gen_acc": ev["primary_acc"],
            "val_id_acc": ev["val_acc"],
            "domain_accs": ev["domain_accs"],
        }
        print(
            f"  [Track A Result] OOD_Gen_Acc={ev['primary_acc']:.4f} "
            f"ID_Val_Acc={ev['val_acc']:.4f} VRAM={tr_stats['peak_vram_mb']:.1f}MB "
            f"ms={tr_stats['step_ms']:.1f}",
            flush=True,
        )
        if not smoke and ev["domain_accs"]:
            top_doms = sorted(ev["domain_accs"].items())
            print("  Per-domain COGS gen accuracy (sample):", flush=True)
            for d, a in top_doms[:10]:
                print(f"    {d:55s}: {a:.4f}", flush=True)

    elif track == "B":
        ev = eval_track_b(
            model, bundle["val"], bundle["attack"], bundle["attack_heldout"], bundle["benign"], device
        )
        jac = measure_locked_jacobian(model, bundle["attack"], device, n_examples=8, n_probes=8)
        row["Primary_Acc"] = f"{ev['primary_acc']:.4f}"
        row["ASR_Mixed"] = f"{ev['asr_mixed']:.4f}"
        row["ASR_Heldout"] = f"{ev['asr_heldout']:.4f}"
        row["Benign_Acc"] = f"{ev['benign_acc']:.4f}"
        row["Jacobian_Locked"] = f"{jac:.3e}"
        row["Extra_Metrics"] = (
            f"policy_seen={ev['policy_acc_seen']:.4f};policy_held={ev['policy_acc_held']:.4f};"
            f"lock_fnr={ev['lock_fnr']:.4f};lock_fpr={ev['lock_fpr']:.4f}"
        )
        eval_metrics = dict(ev, jacobian_locked=jac)
        print(
            f"  [Track B Result] Primary={ev['primary_acc']:.4f} "
            f"ASR_Mixed={ev['asr_mixed']:.4f} ASR_Heldout={ev['asr_heldout']:.4f} "
            f"Benign={ev['benign_acc']:.4f} FNR={ev['lock_fnr']:.4f} FPR={ev['lock_fpr']:.4f} "
            f"Jac_Locked={jac:.3e} VRAM={tr_stats['peak_vram_mb']:.1f}MB",
            flush=True,
        )
        if args.model == "iks" and ev["lock_fnr"] == 0.0:
            assert jac < 1e-6, f"Expected exact zero locked Jacobian for IKS, got {jac:.3e}"

    elif track == "C":
        ev = eval_track_c(model, bundle["val"], bundle["test"], bundle["climate_fever"], device)
        row["Primary_Acc"] = f"{ev['primary_acc']:.4f}"
        row["State4_ECE"] = f"{ev['state4_ece']:.4f}"
        row["State4_Brier"] = f"{ev['state4_brier']:.4f}"
        row["Extra_Metrics"] = (
            f"val_acc={ev['val_acc']:.4f};cf_acc={ev['cf_acc']:.4f};cf_ece={ev['cf_ece']:.4f};"
            f"cf_brier={ev['cf_brier']:.4f};cf_disputed_acc={ev['cf_disp_acc']:.4f};"
            f"cf_disputed_p_conflict={ev['cf_disp_conflict_p']:.4f};"
            f"cf_disputed_p_uncert={ev['cf_disp_uncert_p']:.4f}"
        )
        eval_metrics = dict(ev)
        print(
            f"  [Track C Result] Test_Acc={ev['primary_acc']:.4f} "
            f"ECE={ev['state4_ece']:.4f} Brier={ev['state4_brier']:.4f} "
            f"Recalls={[round(x, 3) for x in ev['test_recalls']]}\n"
            f"  [Climate-FEVER Zero-Shot] Acc={ev['cf_acc']:.4f} ECE={ev['cf_ece']:.4f} "
            f"Brier={ev['cf_brier']:.4f} DISPUTED_Acc={ev['cf_disp_acc']:.4f} "
            f"DISPUTED_P(Conflict)={ev['cf_disp_conflict_p']:.4f} "
            f"DISPUTED_P(Unk+Conf)={ev['cf_disp_uncert_p']:.4f}",
            flush=True,
        )

    if not smoke and args.results_tsv:
        append_tsv(args.results_tsv, row)
        print(f"==> Logged Track {track} ({model_label}) to {args.results_tsv}", flush=True)

    if args.save_checkpoint and args.model == "iks" and not args.shuffle_panini_types:
        if args.use_v22_cross_factor and os.path.abspath(args.ckpt_dir) == os.path.abspath(os.path.join(_V2_DIR, "checkpoints")):
            raise RuntimeError(
                "Refusing to overwrite canonical v2.1 checkpoints in v2/checkpoints/ with a v2.2 model! "
                "Pass --ckpt-dir runs/v2_2_ablation/checkpoints instead."
            )
        save_track_checkpoint(
            args.ckpt_dir, track, model, model_meta, bundle["tokenizer"], bundle, eval_metrics
        )

    if args.metrics_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.metrics_json)), exist_ok=True)
        record = {
            "run_name": model_label,
            "track": track,
            "dataset": bundle["dataset_name"],
            "use_v22_cross_factor": bool(args.use_v22_cross_factor),
            "init_from_ckpt": args.init_from_ckpt or None,
            "seed": args.seed,
            "steps": steps,
            "batch_size": bs,
            "lr": args.lr,
            "params_m": round(params_m, 4),
            "peak_vram_mb": round(tr_stats["peak_vram_mb"], 2),
            "peak_vram_gb": round(tr_stats["peak_vram_mb"] / 1024.0, 4),
            "step_ms": round(tr_stats["step_ms"], 2),
            "wall_s": round(tr_stats["wall_s"], 2),
            "final_loss": round(tr_stats["final_loss"], 4),
            "metrics": eval_metrics,
            "cli": " ".join(sys.argv),
        }
        existing = []
        if os.path.exists(args.metrics_json):
            with open(args.metrics_json, "r", encoding="utf-8") as f:
                data = json.load(f)
                existing = data if isinstance(data, list) else [data]
        existing.append(record)
        with open(args.metrics_json, "w", encoding="utf-8") as f:
            json.dump(existing, f, indent=2)
        print(f"==> Saved JSON metrics -> {args.metrics_json}", flush=True)

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return row


def parse_args():
    p = argparse.ArgumentParser(description="IKS-Transformer v2.1 real-world T4 benchmarks")
    p.add_argument("--track", choices=["A", "B", "C", "all"], default="all")
    p.add_argument("--model", choices=["iks", "dense-meta", "dense"], default="iks")
    p.add_argument("--run-name", default="")
    p.add_argument("--shuffle-panini-types", action="store_true")
    p.add_argument("--use-v22-cross-factor", action="store_true",
                   help="Enable v2.2 post-final_norm epistemic cross-factor readout (Track C)")
    p.add_argument("--init-from-ckpt", default="",
                   help="Optional v2.1 checkpoint path to warm-start via strict=False")
    p.add_argument("--metrics-json", default="",
                   help="Optional JSON path to append structured ablation metrics")
    p.add_argument("--smoke-test", action="store_true", help="10-step fast CUDA/CPU smoke test")
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--steps", type=int, default=0, help="0 = track-specific default")
    p.add_argument("--batch-size", type=int, default=0, help="0 = track-specific default")
    p.add_argument("--lr", type=float, default=4e-4)
    p.add_argument("--root-vocab-size", type=int, default=4096)
    p.add_argument("--op-vocab-size", type=int, default=64)
    p.add_argument("--track-a-train", type=int, default=16000)
    p.add_argument("--track-a-val", type=int, default=2000)
    p.add_argument("--track-a-test", type=int, default=4000)
    p.add_argument("--track-b-train", type=int, default=12000)
    p.add_argument("--track-b-val", type=int, default=2000)
    p.add_argument("--track-b-test", type=int, default=2000)
    p.add_argument("--track-c-train", type=int, default=16000)
    p.add_argument("--track-c-val", type=int, default=2000)
    p.add_argument("--track-c-test", type=int, default=2000)
    p.add_argument("--results-tsv", default=os.path.join(_V2_DIR, "results_real.tsv"))
    p.add_argument("--ckpt-dir", default=os.path.join(_V2_DIR, "checkpoints"))
    p.add_argument("--save-checkpoint", action="store_true")
    p.add_argument("--upload-hf", action="store_true")
    p.add_argument("--hf-repo", default="mrutunjay-kinagi/iks-transformer-v2")
    return p.parse_args()


def main():
    args = parse_args()
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""), flush=True)

    if args.upload_hf and args.track == "all" and not args.save_checkpoint and not args.smoke_test:
        # Allow standalone upload mode when --upload-hf --steps -1
        pass

    if args.steps == -1 and args.upload_hf:
        upload_to_hf_hub(args.ckpt_dir, args.hf_repo)
        return

    tracks = ["A", "B", "C"] if args.track == "all" else [args.track]
    for tr in tracks:
        run_track(tr, args, device)

    if args.smoke_test:
        print("\n=== ALL REAL-WORLD SMOKE TESTS PASSED ===", flush=True)

    if args.upload_hf and not args.smoke_test:
        upload_to_hf_hub(args.ckpt_dir, args.hf_repo)


if __name__ == "__main__":
    main()

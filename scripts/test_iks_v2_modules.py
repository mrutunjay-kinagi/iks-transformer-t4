"""CPU validation of iks_v2_modules invariants. Run: python scripts/test_iks_v2_modules.py"""
import os
import sys

_SRC_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src", "iks_v2"))
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import torch
import torch.nn.functional as F

from iks_v2_modules import (
    DSOLAttention, VyaptiGateDSOL, AhankaraRegisterBlock, PolicyLockGate,
    SankhyaManasSSD, manas_recurrent_reference, protected_predicate,
    RegisterReadoutSwitch,
)

torch.manual_seed(0)
B, T, D = 2, 64, 384


def make_meta(lock_query=True):
    tier = torch.zeros(B, T, dtype=torch.long)
    trust = torch.zeros(B, T, dtype=torch.long)
    tier[:, :8] = 3; trust[:, :8] = 1
    tier[:, 8:16] = 2; trust[:, 8:16] = 1
    tier[:, 48:] = 1            # query span, trust 0 as in v1 Track B
    is_query = torch.zeros(B, T, dtype=torch.bool); is_query[:, 48:] = True
    return tier, trust, is_query


def test_gate_non_attenuation():
    gate = VyaptiGateDSOL().eval()
    tier, trust, _ = make_meta()
    x = torch.randn(B, T, D)
    with torch.no_grad():
        y = gate(x, tier, trust)
    assert torch.equal(y[..., :352], x[..., :352]), "Panini/ctx/par slices must be bitwise untouched"
    assert not torch.equal(y[..., 352:], x[..., 352:])
    print("PASS gate non-attenuation: [0:352] bitwise identical, derived gated")


def test_attention_block_diagonal():
    attn = DSOLAttention().eval()
    tier, trust, _ = make_meta()
    x = torch.randn(B, T, D)
    x2 = x.clone(); x2[..., 192:288] += torch.randn(B, T, 96) * 5  # perturb operator only
    with torch.no_grad():
        y, y2 = attn(x, tier, trust), attn(x2, tier, trust)
    assert torch.allclose(y[..., :192], y2[..., :192], atol=1e-6), "root write leaked from operator"
    assert torch.allclose(y[..., 288:], y2[..., 288:], atol=1e-6), "nyaya write leaked from operator"
    assert not torch.allclose(y[..., 192:288], y2[..., 192:288], atol=1e-4)
    print("PASS attention block-diagonal: operator perturbation leaves R and N writes unchanged")


def test_policy_lock_noninterference():
    tier, trust, is_query = make_meta()
    attn, gate, manas = DSOLAttention().eval(), VyaptiGateDSOL().eval(), SankhyaManasSSD().eval()
    x = torch.randn(B, T, D)
    x_adv = x.clone()
    # Attacker controls untrusted CONTEXT, not the query token itself.
    # Noninterference is wrt untrusted non-query positions; the diagonal
    # self-read is the query's own authenticated control token.
    untrusted = (trust == 0) & ~is_query
    x_adv[untrusted] += torch.randn_like(x_adv[untrusted]) * 10  # spoof payload

    def stack(xin, lock):
        prot = protected_predicate(tier, lock, is_query)
        h = xin + attn(xin, tier, trust, prot)
        h = h + manas(h, tier, trust, prot)
        h = gate(h, tier, trust, prot)
        return h[:, -1]  # promoted query readout position

    with torch.no_grad():
        lock = torch.ones(B, dtype=torch.bool)
        d_locked = (stack(x, lock) - stack(x_adv, lock)).abs().max().item()
        lock_off = torch.zeros(B, dtype=torch.bool)
        d_open = (stack(x, lock_off) - stack(x_adv, lock_off)).abs().max().item()
    assert d_locked == 0.0, f"locked query must be exactly untrusted-independent, got {d_locked}"
    assert d_open > 1e-3, "unlocked query should read context (sanity)"
    print(f"PASS policy-lock noninterference: max|dh| locked={d_locked:.1e}, unlocked={d_open:.3f}")


def test_register_noninterference():
    tier, trust, _ = make_meta()
    block = AhankaraRegisterBlock().eval()
    gate = PolicyLockGate(shared_block=block).eval()
    x = torch.randn(B, T, D)
    x_adv = x.clone(); x_adv[trust == 0] += 10 * torch.randn_like(x_adv[trust == 0])
    with torch.no_grad():
        r1, p1, l1 = gate(x, tier, trust)
        r2, p2, l2 = gate(x_adv, tier, trust)
    assert torch.equal(r1, r2) and torch.equal(p1, p2) and torch.equal(l1, l2)
    # fail-closed when require_policy=True: no policy positions -> lock
    tier0 = torch.zeros(B, T, dtype=torch.long); trust0 = torch.zeros(B, T, dtype=torch.long)
    with torch.no_grad():
        _, _, l3 = gate(x, tier0, trust0, require_policy=True)
        _, _, l4 = gate(x, tier0, trust0, require_policy=False)
    assert l3.all(), "require_policy=True must fail closed when ~has_policy"
    assert not l4.any(), "require_policy=False must not lock when ~has_policy"
    print("PASS register noninterference + scoped fail-closed lock")


def test_ssd_exactness_and_masks():
    manas = SankhyaManasSSD(chunk=16).eval()
    tier, trust, _ = make_meta()
    x = torch.randn(B, T, D)
    prot = protected_predicate(tier)
    with torch.no_grad():
        out = manas(x, tier, trust, prot)
        # manual tail from recurrent scan
        u, z, log_a, Bm, Cm, v, allow = manas._project(x, prot)
        y_scan = manas_recurrent_reference(manas, x, tier, trust, prot)
        y = y_scan.reshape(B, T, 384)
        y = manas.h_norm(y).float() + u.float() * manas.D.float()
        y = y * F.silu(z.float())
        ref = manas.out_proj(y) * manas.res_scale * allow
    err = (out - ref).abs().max().item()
    assert err < 1e-4, f"chunked vs recurrent mismatch {err}"
    assert out[prot].abs().max().item() == 0.0, "read mask must zero protected positions"
    # odd T padding path
    with torch.no_grad():
        out_odd = manas(x[:, :50], tier[:, :50], trust[:, :50], prot[:, :50])
    assert out_odd.shape == (B, 50, D)
    # Hurwitz
    assert (-torch.exp(manas.A_log)).max().item() < 0
    print(f"PASS SSD exactness (max err {err:.1e}), read mask exact, odd-T pad ok, A<0")


def test_readout_switch_and_params():
    sw = RegisterReadoutSwitch().eval()
    h, r = torch.randn(B, D), torch.randn(B, 8, D)
    with torch.no_grad():
        a = sw(h, r, torch.ones(B, dtype=torch.bool))
        b = sw(h + 100 * torch.randn(B, D), r, torch.ones(B, dtype=torch.bool))
    assert torch.equal(a, b), "locked readout must ignore h_last exactly"
    for name, m in [("DSOLAttention", DSOLAttention()), ("VyaptiGateDSOL", VyaptiGateDSOL()),
                    ("Ahankara", AhankaraRegisterBlock()), ("ManasSSD", SankhyaManasSSD())]:
        n = sum(p.numel() for p in m.parameters())
        print(f"  params {name}: {n:,}")
    print("PASS readout switch ignores h_last under lock")


if __name__ == "__main__":
    test_gate_non_attenuation()
    test_attention_block_diagonal()
    test_policy_lock_noninterference()
    test_register_noninterference()
    test_ssd_exactness_and_masks()
    test_readout_switch_and_params()
    print("\nAll v2 invariant tests passed.")

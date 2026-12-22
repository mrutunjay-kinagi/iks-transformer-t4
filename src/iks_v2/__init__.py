"""IKS-Transformer v2 / v2.2 core library package."""

from .iks_v2_modules import (  # noqa: F401
    AhankaraRegisterBlock,
    DSOLAttention,
    GroupRMSNorm,
    PolicyLockGate,
    RegisterReadoutSwitch,
    RMSNorm,
    RotaryEmbedding,
    SankhyaManasSSD,
    SwiGLU,
    VyaptiGateDSOL,
    apply_rope,
    dsol_embed,
    protected_predicate,
)
from .model_iks_v2 import (  # noqa: F401
    DenseBaselineV2,
    IKSConfigV2,
    IKSTransformerV2,
    SyadvadaEvidentialHead,
    V22EpistemicCrossFactorReadout,
    count_parameters,
    load_v21_checkpoint_into_v22,
    match_params_via_d_ff,
)

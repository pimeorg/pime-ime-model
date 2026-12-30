"""
IME V4 Unified Model & Tokenizer Configuration (`V = 10,240`).

Supports all 4 V4 tiers sharing the exact same single-char CN + EN-BPE tokenizer,
training pipeline, offline Qwen/DeepSeek 4-way distillation cache, and C11 runtime:
  - IME-Mini-14M       (13.68M Dense,  ~11.8 MB .imebin v2 Q4) -> RTX 4060 exploration & Mobile/WASM
  - IME-Mid-36M        (36.20M Dense,  ~25.9 MB .imebin v2 Q4) -> Dense ablation baseline
  - IME-MoE-137M-A27M  (136.55M MoE,   ~86.0 MB .imebin v2 Q4, 27.3M active bb) -> Low-risk MoE
  - IME-MoE-148M-A23M  (148.39M MoE,   ~93.2 MB .imebin v2 Q4, 23.4M active bb) -> Desktop Flagship (<= 100 MB)
"""

from dataclasses import asdict, dataclass

# Reserved 32 control & domain tokens (IDs 0..31)
PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
PRE_ID = 3
SUF_ID = 4
MID_ID = 5
APP_IM_ID = 6
APP_DOC_ID = 7
APP_CODE_ID = 8
APP_SEARCH_ID = 9
PY_ID = 10
OUT_ID = 11

SPECIAL_TOKENS_V4 = [
    "<PAD>",
    "<BOS>",
    "<EOS>",
    "<PRE>",
    "<SUF>",
    "<MID>",
    "<APP_IM>",
    "<APP_DOC>",
    "<APP_CODE>",
    "<APP_SEARCH>",
    "<PY>",
    "<OUT>",
] + [f"<RES{i}>" for i in range(20)]  # Total = 32

assert len(SPECIAL_TOKENS_V4) == 32

DOMAIN_TO_TOKEN_ID_V4 = {
    "im": APP_IM_ID,
    "doc": APP_DOC_ID,
    "code": APP_CODE_ID,
    "search": APP_SEARCH_ID,
}


@dataclass
class IMEConfigV4:
    vocab_size: int = 10240
    emb_dim: int = 384
    hidden_dim: int = 384
    n_layers: int = 6
    n_heads: int = 6
    n_kv_heads: int = 2
    head_dim: int = 64
    ffn_dim: int = 1024  # Used when n_experts == 0 (Dense)
    # Sparse MoE fields (DeepSeek-style Shared Expert + Fine-Grained Top-K Routed Experts)
    n_experts: int = 0       # 0 = Dense FFN; >0 = Sparse MoE
    top_k: int = 2           # Number of routed experts active per token
    ffn_shared: int = 0      # Shared expert SwiGLU hidden dim (multiple of 32)
    ffn_expert: int = 0      # Per-routed-expert SwiGLU hidden dim (multiple of 32)
    router_z_loss_coef: float = 1e-3
    bias_update_speed: float = 1e-3  # Aux-loss-free load balancing bias step
    # Sequence & architecture
    max_seq_len: int = 512
    rope_theta: float = 10000.0
    rms_norm_eps: float = 1e-6
    qk_norm: bool = True
    mtp_heads: int = 2
    use_output_bias: bool = True
    # V4.5 Engram N-gram Memory & Asymmetric Edge Quantization (0 / False = v2 default)
    engram_rows: int = 0       # e.g. 500009 (prime) for PQ16 hashed 2-gram + 3-gram memory
    engram_dim: int = 64       # per-entry embedding dim (must be divisible by engram_pq_subvecs)
    engram_pq_subvecs: int = 16
    edge_layers_w8: bool = False  # True -> keep Layer 0 & Layer L-1 at W8, middle layers Q4_G32

    def is_moe(self) -> bool:
        return self.n_experts > 0

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "IMEConfigV4":
        valid = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


def mini_14m_config(vocab_size: int = 10240) -> IMEConfigV4:
    """IME-Mini-14M: 13.68M Dense (~10.0 MB weights + 1.8 MB aux = ~11.8 MB .imebin v2). No 64-dim bottleneck!"""
    return IMEConfigV4(
        vocab_size=vocab_size,
        emb_dim=384,
        hidden_dim=384,
        n_layers=6,
        n_heads=6,
        n_kv_heads=2,
        head_dim=64,
        ffn_dim=1024,
        n_experts=0,
        max_seq_len=512,
        mtp_heads=2,
    )


def mid_36m_config(vocab_size: int = 10240) -> IMEConfigV4:
    """IME-Mid-36M: 36.20M Dense (~24.1 MB weights + 1.8 MB aux = ~25.9 MB .imebin v2)."""
    return IMEConfigV4(
        vocab_size=vocab_size,
        emb_dim=512,
        hidden_dim=512,
        n_layers=10,
        n_heads=8,
        n_kv_heads=2,
        head_dim=64,
        ffn_dim=1536,
        n_experts=0,
        max_seq_len=512,
        mtp_heads=2,
    )


def moe_137m_a27m_config(vocab_size: int = 10240) -> IMEConfigV4:
    """IME-MoE-137M-A27M: 136.55M Total / 27.29M Active Backbone (~86.0 MB .imebin v2)."""
    return IMEConfigV4(
        vocab_size=vocab_size,
        emb_dim=512,
        hidden_dim=512,
        n_layers=10,
        n_heads=8,
        n_kv_heads=2,
        head_dim=64,
        ffn_dim=0,
        n_experts=16,
        top_k=2,
        ffn_shared=384,
        ffn_expert=480,
        max_seq_len=512,
        mtp_heads=3,
    )


def moe_148m_a23m_config(vocab_size: int = 10240) -> IMEConfigV4:
    """IME-MoE-148M-A23M Flagship: 148.39M Total / 23.40M Active Backbone (~93.2 MB .imebin v2, <= 100 MB)."""
    return IMEConfigV4(
        vocab_size=vocab_size,
        emb_dim=512,
        hidden_dim=512,
        n_layers=10,
        n_heads=8,
        n_kv_heads=2,
        head_dim=64,
        ffn_dim=0,
        n_experts=24,
        top_k=2,
        ffn_shared=384,
        ffn_expert=352,
        max_seq_len=512,
        mtp_heads=3,
    )


def moe_proto_32m_config(vocab_size: int = 10240) -> IMEConfigV4:
    """Small 32M MoE prototype (8e top-2, ~11M active bb) for fast RTX 4060 routing verification."""
    return IMEConfigV4(
        vocab_size=vocab_size,
        emb_dim=384,
        hidden_dim=384,
        n_layers=6,
        n_heads=6,
        n_kv_heads=2,
        head_dim=64,
        ffn_dim=0,
        n_experts=8,
        top_k=2,
        ffn_shared=256,
        ffn_expert=384,
        max_seq_len=512,
        mtp_heads=2,
    )


def mid_36m_engram_config(vocab_size: int = 14336) -> IMEConfigV4:
    """
    IME-V4.5-Engram-36M: Same 36M compute backbone + 14.3K mixed CN-EN vocab +
    500K×64 PQ16 Hashed N-gram Engram Memory (~8.1 MB, 0 extra compute params) +
    Asymmetric W8 Edge Layers (Layer 0 & Layer L-1) + Q4_G32 middle layers (~37.2 MB .imebin v3).
    """
    return IMEConfigV4(
        vocab_size=vocab_size,
        emb_dim=512,
        hidden_dim=512,
        n_layers=10,
        n_heads=8,
        n_kv_heads=2,
        head_dim=64,
        ffn_dim=1536,
        n_experts=0,
        max_seq_len=512,
        mtp_heads=1,
        engram_rows=500009,
        engram_dim=64,
        engram_pq_subvecs=16,
        edge_layers_w8=True,
    )


def moe_50m_engram_config(vocab_size: int = 16384) -> IMEConfigV4:
    """
    IME-V5-Apex-MoE-50M (<= 50.0M compute MoE params, ~15.42M active backbone!):
      - 10L, d=512, GQA 8Q/2KV (hd=64), QK-Norm, RoPE, V=16,384 (6,500 single-char CJK + 9.5K EN/tech)
      - DeepSeek-V3 Fine-Grained Aux-Loss-Free MoE: 1 Shared (256) + 12 Routed Top-2 (160) -> C(12,2)=66 paths/layer
      - 3 MTP Speculative Decoding Heads (3-4 tok/pass for <PY> -> <OUT> whole-sentence composition!)
      - 1,000,003 x 64 PQ16 Hashed N-gram Engram Memory (16 MB, zero compute FLOPs, matching Zhiyi Feather 1M scale)
      - Asymmetric W8 Edge Layers (Layer 0 & 9) + Q4_G32 Middle 8 MoE Layers (.imebin v3 / IMEB0003)
      - Exact compute params = 49.33M (strictly <= 50M!)
    """
    return IMEConfigV4(
        vocab_size=vocab_size,
        emb_dim=512,
        hidden_dim=512,
        n_layers=10,
        n_heads=8,
        n_kv_heads=2,
        head_dim=64,
        ffn_dim=0,
        n_experts=12,
        top_k=2,
        ffn_shared=256,
        ffn_expert=160,
        max_seq_len=512,
        mtp_heads=3,
        engram_rows=1000003,
        engram_dim=64,
        engram_pq_subvecs=16,
        edge_layers_w8=True,
    )


PRESETS_V4 = {
    "mini_14m": mini_14m_config,
    "mid_36m": mid_36m_config,
    "mid_36m_engram": mid_36m_engram_config,
    "moe_proto_32m": moe_proto_32m_config,
    "moe_50m_engram": moe_50m_engram_config,
    "moe_137m": moe_137m_a27m_config,
    "moe_148m": moe_148m_a23m_config,
}

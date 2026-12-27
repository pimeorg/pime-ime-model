from dataclasses import asdict, dataclass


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

SPECIAL_TOKENS = [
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
    "<RES0>",
    "<RES1>",
    "<RES2>",
    "<RES3>",
    "<RES4>",
    "<RES5>",
]

DOMAIN_TO_TOKEN_ID = {
    "im": APP_IM_ID,
    "doc": APP_DOC_ID,
    "code": APP_CODE_ID,
    "search": APP_SEARCH_ID,
}


@dataclass
class IMEConfig:
    vocab_size: int = 12288
    emb_dim: int = 64
    hidden_dim: int = 256
    n_layers: int = 8
    n_heads: int = 4
    n_kv_heads: int = 2
    head_dim: int = 64
    ffn_dim: int = 512
    max_seq_len: int = 256
    rope_theta: float = 10000.0
    rms_norm_eps: float = 1e-6
    qk_norm: bool = True
    mtp_heads: int = 2
    use_output_bias: bool = True

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "IMEConfig":
        valid = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


def student_config(vocab_size: int = 12288) -> IMEConfig:
    """IME-5.5M: Ultra-small cross-platform student (~3.8 MB Q4_G32 + W8_Emb + embedded vocab)."""
    return IMEConfig(
        vocab_size=vocab_size,
        emb_dim=64,
        hidden_dim=256,
        n_layers=8,
        n_heads=4,
        n_kv_heads=2,
        head_dim=64,
        ffn_dim=512,
        max_seq_len=256,
        rope_theta=10000.0,
        rms_norm_eps=1e-6,
        qk_norm=True,
        mtp_heads=2,
        use_output_bias=True,
    )


def teacher_config(vocab_size: int = 12288) -> IMEConfig:
    """
    Teacher-32.5M: Compute-optimal same-tokenizer bridge teacher (~6x student params, ~7.5x backbone).
    Converges deeply in ~55 min on RTX 5060 and enables ~55K+ tok/s online full-vocab KL distillation.
    """
    return IMEConfig(
        vocab_size=vocab_size,
        emb_dim=512,
        hidden_dim=512,
        n_layers=10,
        n_heads=8,
        n_kv_heads=2,
        head_dim=64,
        ffn_dim=1280,
        max_seq_len=256,
        rope_theta=10000.0,
        rms_norm_eps=1e-6,
        qk_norm=True,
        mtp_heads=0,
        use_output_bias=True,
    )


def teacher_61m_config(vocab_size: int = 12288) -> IMEConfig:
    """Optional larger Teacher-61M preset for multi-hour runs."""
    return IMEConfig(
        vocab_size=vocab_size,
        emb_dim=640,
        hidden_dim=640,
        n_layers=12,
        n_heads=10,
        n_kv_heads=2,
        head_dim=64,
        ffn_dim=1792,
        max_seq_len=256,
        rope_theta=10000.0,
        rms_norm_eps=1e-6,
        qk_norm=True,
        mtp_heads=0,
        use_output_bias=True,
    )

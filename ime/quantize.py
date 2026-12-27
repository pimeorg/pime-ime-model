"""
Exact .imebin v1 binary serializer/deserializer for cross-platform deployment
(C11 / AVX2 / ARM NEON / WASM SIMD128 / JS / Python).

Binary Layout (all little-endian, 64-byte aligned sections):
  [0..256)              Fixed 256-byte header
  [tok_off..tok_end)    Embedded compact BPE tokenizer blob (UTF-8 tokens + merge pairs)
  [w_off..w_end)        Deterministic quantized weights in fixed layer order

Quantization Modes:
  QUANT_W8     = 1  -> All 2D weights: symmetric per-row INT8 + FP32 scale
  QUANT_Q4_G32 = 2  -> Backbone linears (q,k,v,o,gate,up,down): symmetric Group-32 INT4
                       packed 2 nibbles/byte (unsigned shifted +8) + FP32 scale per group;
                       Embedding / emb_in / emb_out / mtp_projs: per-row INT8 + FP32 scale
"""

import json
import struct
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch

from .config import IMEConfig
from .model import IMETransformer

MAGIC = b"IMEB0001"
HEADER_SIZE = 256
QUANT_W8 = 1
QUANT_Q4_G32 = 2
Q4_GROUP_SIZE = 32


def align64(n: int) -> int:
    return (n + 63) & ~63


def quantize_w8_per_row(w: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """w: [rows, cols] float32 -> q: int8 [rows, cols], scales: float32 [rows]"""
    w = np.ascontiguousarray(w, dtype=np.float32)
    amax = np.maximum(np.max(np.abs(w), axis=1), 1e-8)
    scales = (amax / 127.0).astype(np.float32)
    q = np.clip(np.round(w / scales[:, None]), -127, 127).astype(np.int8)
    return q, scales


def quantize_q4_g32(w: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    w: [rows, cols] float32 (cols % 32 == 0)
    -> packed: uint8 [rows, cols//2] where low nibble = q[2i]+8, high nibble = q[2i+1]+8
    -> scales: float32 [rows, cols//32]
    """
    w = np.ascontiguousarray(w, dtype=np.float32)
    rows, cols = w.shape
    assert cols % Q4_GROUP_SIZE == 0, f"cols={cols} must be divisible by 32"
    n_groups = cols // Q4_GROUP_SIZE
    wg = w.reshape(rows, n_groups, Q4_GROUP_SIZE)
    amax = np.maximum(np.max(np.abs(wg), axis=2), 1e-8)
    scales = (amax / 7.0).astype(np.float32)
    q = np.clip(np.round(wg / scales[:, :, None]), -8, 7).astype(np.int32).reshape(rows, cols)
    u = (q + 8).astype(np.uint8)  # 0..15
    packed = (u[:, 0::2] | (u[:, 1::2] << 4)).astype(np.uint8)
    return packed, scales


def dequantize_w8_per_row(q: np.ndarray, scales: np.ndarray) -> np.ndarray:
    return q.astype(np.float32) * scales[:, None]


def dequantize_q4_g32(packed: np.ndarray, scales: np.ndarray) -> np.ndarray:
    rows, half_cols = packed.shape
    cols = half_cols * 2
    lo = (packed & 0x0F).astype(np.int32) - 8
    hi = ((packed >> 4) & 0x0F).astype(np.int32) - 8
    q = np.empty((rows, cols), dtype=np.float32)
    q[:, 0::2] = lo
    q[:, 1::2] = hi
    return (q.reshape(rows, cols // Q4_GROUP_SIZE, Q4_GROUP_SIZE) * scales[:, :, None]).reshape(rows, cols)


def pack_tokenizer_blob(tokenizer_json_path: str) -> bytes:
    """
    Pack HuggingFace BPE tokenizer.json into a minimal binary blob for C/JS runtimes:
      uint32 vocab_size
      uint32 num_merges
      For id in 0..vocab_size-1:
        uint16 byte_len, bytes[byte_len] (UTF-8 token piece)
      For merge_rank in 0..num_merges-1:
        uint16 left_id, uint16 right_id, uint16 merged_id
    """
    with open(tokenizer_json_path, "r", encoding="utf-8") as f:
        tj = json.load(f)

    vocab: Dict[str, int] = tj["model"]["vocab"]
    inv_vocab = [""] * len(vocab)
    for piece, tid in vocab.items():
        if tid < len(inv_vocab):
            inv_vocab[tid] = piece

    # Ensure added_tokens (special tokens) are reflected at their exact IDs
    for at in tj.get("added_tokens", []):
        tid = at["id"]
        if tid < len(inv_vocab):
            inv_vocab[tid] = at["content"]

    merges_raw = tj["model"].get("merges", [])
    merge_triples = []
    for m in merges_raw:
        if isinstance(m, str):
            a, b = m.split(" ", 1)
        else:
            a, b = m[0], m[1]
        ab = a + b
        if a in vocab and b in vocab and ab in vocab:
            merge_triples.append((vocab[a], vocab[b], vocab[ab]))

    buf = bytearray()
    buf += struct.pack("<II", len(inv_vocab), len(merge_triples))
    for piece in inv_vocab:
        b = piece.encode("utf-8")
        buf += struct.pack("<H", len(b)) + b
    for a_id, b_id, ab_id in merge_triples:
        buf += struct.pack("<HHH", a_id, b_id, ab_id)
    return bytes(buf)


def _append_w8(buf: bytearray, tensor: torch.Tensor):
    q, s = quantize_w8_per_row(tensor.detach().float().cpu().numpy())
    buf += s.tobytes()
    buf += q.tobytes()


def _append_q4(buf: bytearray, tensor: torch.Tensor):
    p, s = quantize_q4_g32(tensor.detach().float().cpu().numpy())
    buf += s.tobytes()
    buf += p.tobytes()


def _append_f32(buf: bytearray, tensor: torch.Tensor):
    buf += np.ascontiguousarray(tensor.detach().float().cpu().numpy(), dtype=np.float32).tobytes()


def export_imebin(
    model: IMETransformer,
    tokenizer_json_path: str,
    out_path: str,
    quant_mode: int = QUANT_Q4_G32,
) -> dict:
    """Export IMETransformer + embedded tokenizer to a single .imebin file."""
    cfg = model.cfg
    tok_blob = pack_tokenizer_blob(tokenizer_json_path)

    wbuf = bytearray()
    # 1. Token embedding (always W8)
    _append_w8(wbuf, model.token_emb.weight)

    # 2. Factorized input/output projections (always W8 to protect narrow emb_dim)
    if model.factorized:
        _append_w8(wbuf, model.emb_in_proj.weight)
        _append_w8(wbuf, model.emb_out_proj.weight)

    # 3. Output bias (FP32)
    if model.out_bias is not None:
        _append_f32(wbuf, model.out_bias)

    # 4. Transformer layers
    lin_writer = _append_q4 if quant_mode == QUANT_Q4_G32 else _append_w8
    for layer in model.layers:
        _append_f32(wbuf, layer.attn_norm.weight)
        _append_f32(wbuf, layer.ffn_norm.weight)
        if cfg.qk_norm:
            _append_f32(wbuf, layer.attn.q_norm.weight)
            _append_f32(wbuf, layer.attn.k_norm.weight)
        lin_writer(wbuf, layer.attn.q_proj.weight)
        lin_writer(wbuf, layer.attn.k_proj.weight)
        lin_writer(wbuf, layer.attn.v_proj.weight)
        lin_writer(wbuf, layer.attn.o_proj.weight)
        lin_writer(wbuf, layer.ffn.gate_proj.weight)
        lin_writer(wbuf, layer.ffn.up_proj.weight)
        lin_writer(wbuf, layer.ffn.down_proj.weight)

    # 5. Final norm
    _append_f32(wbuf, model.final_norm.weight)

    # 6. MTP heads (always W8)
    for norm, proj in zip(model.mtp_norms, model.mtp_projs):
        _append_f32(wbuf, norm.weight)
        _append_w8(wbuf, proj.weight)

    tok_off = align64(HEADER_SIZE)
    w_off = align64(tok_off + len(tok_blob))
    total_size = w_off + len(wbuf)

    header = struct.pack(
        "<8sIIIIIIIIIIIIffIIII",
        MAGIC,
        1,  # format_version
        quant_mode,
        cfg.vocab_size,
        cfg.emb_dim,
        cfg.hidden_dim,
        cfg.n_layers,
        cfg.n_heads,
        cfg.n_kv_heads,
        cfg.head_dim,
        cfg.ffn_dim,
        cfg.max_seq_len,
        cfg.mtp_heads,
        float(cfg.rope_theta),
        float(cfg.rms_norm_eps),
        int(cfg.qk_norm),
        int(cfg.use_output_bias),
        tok_off,
        len(tok_blob),
    )
    header += struct.pack("<II", w_off, len(wbuf))
    header = header.ljust(HEADER_SIZE, b"\x00")

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(header)
        f.write(b"\x00" * (tok_off - len(header)))
        f.write(tok_blob)
        f.write(b"\x00" * (w_off - (tok_off + len(tok_blob))))
        f.write(wbuf)

    return {
        "path": str(out_path),
        "quant_mode": "Q4_G32" if quant_mode == QUANT_Q4_G32 else "W8",
        "tokenizer_bytes": len(tok_blob),
        "weights_bytes": len(wbuf),
        "total_bytes": total_size,
        "total_mb": round(total_size / (1024 * 1024), 3),
    }


def load_dequantized_to_pytorch(imebin_path: str) -> Tuple[IMETransformer, dict]:
    """Load an .imebin file and reconstruct exact dequantized weights in PyTorch for parity & eval."""
    raw = Path(imebin_path).read_bytes()
    fields = struct.unpack_from("<8sIIIIIIIIIIIIffIIIIII", raw, 0)
    magic = fields[0]
    assert magic == MAGIC, f"Invalid magic: {magic}"
    (
        _,
        version,
        quant_mode,
        vocab_size,
        emb_dim,
        hidden_dim,
        n_layers,
        n_heads,
        n_kv_heads,
        head_dim,
        ffn_dim,
        max_seq_len,
        mtp_heads,
        rope_theta,
        rms_norm_eps,
        qk_norm,
        use_bias,
        tok_off,
        tok_len,
        w_off,
        w_len,
    ) = fields

    cfg = IMEConfig(
        vocab_size=vocab_size,
        emb_dim=emb_dim,
        hidden_dim=hidden_dim,
        n_layers=n_layers,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        ffn_dim=ffn_dim,
        max_seq_len=max_seq_len,
        rope_theta=rope_theta,
        rms_norm_eps=rms_norm_eps,
        qk_norm=bool(qk_norm),
        mtp_heads=mtp_heads,
        use_output_bias=bool(use_bias),
    )
    model = IMETransformer(cfg)
    pos = w_off

    def read_f32(shape):
        nonlocal pos
        n = int(np.prod(shape))
        arr = np.frombuffer(raw, dtype=np.float32, count=n, offset=pos).reshape(shape).copy()
        pos += n * 4
        return torch.from_numpy(arr)

    def read_w8(rows, cols):
        nonlocal pos
        s = np.frombuffer(raw, dtype=np.float32, count=rows, offset=pos).copy()
        pos += rows * 4
        q = np.frombuffer(raw, dtype=np.int8, count=rows * cols, offset=pos).reshape(rows, cols).copy()
        pos += rows * cols
        return torch.from_numpy(dequantize_w8_per_row(q, s))

    def read_q4(rows, cols):
        nonlocal pos
        ng = cols // Q4_GROUP_SIZE
        s = np.frombuffer(raw, dtype=np.float32, count=rows * ng, offset=pos).reshape(rows, ng).copy()
        pos += rows * ng * 4
        p = np.frombuffer(raw, dtype=np.uint8, count=rows * (cols // 2), offset=pos).reshape(rows, cols // 2).copy()
        pos += rows * (cols // 2)
        return torch.from_numpy(dequantize_q4_g32(p, s))

    read_lin = read_q4 if quant_mode == QUANT_Q4_G32 else read_w8

    with torch.no_grad():
        model.token_emb.weight.copy_(read_w8(vocab_size, emb_dim))
        if model.factorized:
            model.emb_in_proj.weight.copy_(read_w8(hidden_dim, emb_dim))
            model.emb_out_proj.weight.copy_(read_w8(emb_dim, hidden_dim))
        if model.out_bias is not None:
            model.out_bias.copy_(read_f32((vocab_size,)))
        for layer in model.layers:
            layer.attn_norm.weight.copy_(read_f32((hidden_dim,)))
            layer.ffn_norm.weight.copy_(read_f32((hidden_dim,)))
            if cfg.qk_norm:
                layer.attn.q_norm.weight.copy_(read_f32((head_dim,)))
                layer.attn.k_norm.weight.copy_(read_f32((head_dim,)))
            layer.attn.q_proj.weight.copy_(read_lin(n_heads * head_dim, hidden_dim))
            layer.attn.k_proj.weight.copy_(read_lin(n_kv_heads * head_dim, hidden_dim))
            layer.attn.v_proj.weight.copy_(read_lin(n_kv_heads * head_dim, hidden_dim))
            layer.attn.o_proj.weight.copy_(read_lin(hidden_dim, n_heads * head_dim))
            layer.ffn.gate_proj.weight.copy_(read_lin(ffn_dim, hidden_dim))
            layer.ffn.up_proj.weight.copy_(read_lin(ffn_dim, hidden_dim))
            layer.ffn.down_proj.weight.copy_(read_lin(hidden_dim, ffn_dim))
        model.final_norm.weight.copy_(read_f32((hidden_dim,)))
        for norm, proj in zip(model.mtp_norms, model.mtp_projs):
            norm.weight.copy_(read_f32((hidden_dim,)))
            proj.weight.copy_(read_w8(emb_dim, hidden_dim))

    assert pos == w_off + w_len, f"Weight byte mismatch: read {pos - w_off}, expected {w_len}"
    meta = {"version": version, "quant_mode": quant_mode, "tok_off": tok_off, "tok_len": tok_len}
    return model, meta

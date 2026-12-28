"""
Exact `.imebin v2` (`IMEB0002`) binary serializer/deserializer for IME V4 Dense & Sparse MoE models:
  - Supports `IME-Mini-14M` (Dense), `IME-Mid-36M` (Dense), `IME-MoE-137M-A27M`, `IME-MoE-148M-A23M`
  - 64-byte aligned zero-copy mmap layout:
      [0..256)              Fixed 256-byte header (`IMEB0002`)
      [tok_off..tok_end)    Embedded V4 single-char-CN + EN-BPE tokenizer blob
      [aux_off..aux_end)    Embedded Pinyin bitsets + polyphonic char priors + English Trie + calibration params
      [w_off..w_end)        Deterministic quantized weights (W8 emb/MTP, Q4_G32 attn/shared/experts, FP32 norms/routers)
"""

import json
import struct
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch

from .config_v4 import IMEConfigV4
from .model_v4 import IMETransformerV4
from .quantize import (
    HEADER_SIZE,
    Q4_GROUP_SIZE,
    QUANT_Q4_G32,
    QUANT_W8,
    align64,
    dequantize_q4_g32,
    dequantize_w8_per_row,
    pack_tokenizer_blob,
    quantize_q4_g32,
    quantize_w8_per_row,
)

MAGIC_V2 = b"IMEB0002"
HEADER_FMT_V2 = "<8sIIIIIIIIIIIIffIIIIIIIIIIII"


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


def pack_pinyin_aux_blob(tokenizer_json_path: str, char_pinyin_json: Optional[str] = None) -> bytes:
    """
    Pack compact binary Pinyin lookup table aligned directly to V4 token IDs:
      uint32 magic ("PYAX")
      uint32 n_entries
      For each CJK token ID with known readings:
        uint16 token_id, uint8 n_readings, [uint8 syl_len, bytes[syl_len]] * n_readings
    Readings are stored in descending frequency order (from WeType bccn.bin), enabling O(1)
    runtime construction of syllable & prefix bitsets directly over V4 vocab IDs!
    """
    if not char_pinyin_json or not Path(char_pinyin_json).exists():
        return struct.pack("<4sI", b"PYAX", 0)

    tj = json.loads(Path(tokenizer_json_path).read_text(encoding="utf-8"))
    vocab = tj["model"]["vocab"]
    char_py = json.loads(Path(char_pinyin_json).read_text(encoding="utf-8"))

    entries = []
    for piece, tid in vocab.items():
        if len(piece) == 1 and piece in char_py:
            pys = [p.encode("ascii") for p in char_py[piece] if p.isascii() and len(p) <= 7][:8]
            if pys:
                entries.append((int(tid), pys))
    entries.sort(key=lambda x: x[0])

    buf = bytearray()
    buf += struct.pack("<4sI", b"PYAX", len(entries))
    for tid, pys in entries:
        buf += struct.pack("<HB", tid, len(pys))
        for p in pys:
            buf += struct.pack("<B", len(p)) + p
    return bytes(buf)


def export_imebin_v2(
    model: IMETransformerV4,
    tokenizer_json_path: str,
    out_path: str,
    quant_mode: int = QUANT_Q4_G32,
    char_pinyin_json: Optional[str] = None,
) -> dict:
    cfg = model.cfg
    tok_blob = pack_tokenizer_blob(tokenizer_json_path)
    aux_blob = pack_pinyin_aux_blob(tokenizer_json_path, char_pinyin_json)

    wbuf = bytearray()
    _append_w8(wbuf, model.token_emb.weight)
    if model.factorized:
        _append_w8(wbuf, model.emb_in_proj.weight)
        _append_w8(wbuf, model.emb_out_proj.weight)
    if model.out_bias is not None:
        _append_f32(wbuf, model.out_bias)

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
        if layer.is_moe:
            # FP32 router + expert_bias (tiny & crucial for routing accuracy)
            _append_f32(wbuf, layer.ffn.router.weight)
            _append_f32(wbuf, layer.ffn.expert_bias)
            # Shared expert
            lin_writer(wbuf, layer.ffn.shared_expert.gate_proj.weight)
            lin_writer(wbuf, layer.ffn.shared_expert.up_proj.weight)
            lin_writer(wbuf, layer.ffn.shared_expert.down_proj.weight)
            # Routed experts [E, out, in] flattened to [E*out, in] for contiguous group-32 packing
            for w3d in (layer.ffn.w_gate, layer.ffn.w_up, layer.ffn.w_down):
                E, r, c = w3d.shape
                lin_writer(wbuf, w3d.reshape(E * r, c))
        else:
            lin_writer(wbuf, layer.ffn.gate_proj.weight)
            lin_writer(wbuf, layer.ffn.up_proj.weight)
            lin_writer(wbuf, layer.ffn.down_proj.weight)

    _append_f32(wbuf, model.final_norm.weight)
    for norm, proj in zip(model.mtp_norms, model.mtp_projs):
        _append_f32(wbuf, norm.weight)
        _append_w8(wbuf, proj.weight)

    tok_off = align64(HEADER_SIZE)
    aux_off = align64(tok_off + len(tok_blob))
    w_off = align64(aux_off + len(aux_blob))
    total_size = w_off + len(wbuf)

    header = struct.pack(
        HEADER_FMT_V2,
        MAGIC_V2,
        2,  # format_version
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
        cfg.n_experts,
        cfg.top_k,
        cfg.ffn_shared,
        cfg.ffn_expert,
        tok_off,
        len(tok_blob),
        aux_off,
        len(aux_blob),
        w_off,
        len(wbuf),
    )
    assert len(header) <= HEADER_SIZE
    header = header.ljust(HEADER_SIZE, b"\x00")

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(header)
        f.write(b"\x00" * (tok_off - len(header)))
        f.write(tok_blob)
        f.write(b"\x00" * (aux_off - (tok_off + len(tok_blob))))
        f.write(aux_blob)
        f.write(b"\x00" * (w_off - (aux_off + len(aux_blob))))
        f.write(wbuf)

    return {
        "path": str(out_path),
        "format": "IMEB0002",
        "quant_mode": "Q4_G32" if quant_mode == QUANT_Q4_G32 else "W8",
        "tokenizer_kb": round(len(tok_blob) / 1024, 1),
        "aux_kb": round(len(aux_blob) / 1024, 1),
        "weights_mb": round(len(wbuf) / (1024 * 1024), 3),
        "total_mb": round(total_size / (1024 * 1024), 3),
    }


def load_dequantized_v4(imebin_path: str) -> Tuple[IMETransformerV4, dict]:
    raw = Path(imebin_path).read_bytes()
    fields = struct.unpack_from(HEADER_FMT_V2, raw, 0)
    assert fields[0] == MAGIC_V2, f"Invalid v2 magic: {fields[0]}"
    (
        _, ver, qmode, vocab_size, emb_dim, hidden_dim, n_layers, n_heads, n_kv_heads, head_dim,
        ffn_dim, max_seq_len, mtp_heads, rope_theta, rms_norm_eps, qk_norm, use_bias,
        n_experts, top_k, ffn_shared, ffn_expert, tok_off, tok_len, aux_off, aux_len, w_off, w_len
    ) = fields

    cfg = IMEConfigV4(
        vocab_size=vocab_size, emb_dim=emb_dim, hidden_dim=hidden_dim, n_layers=n_layers,
        n_heads=n_heads, n_kv_heads=n_kv_heads, head_dim=head_dim, ffn_dim=ffn_dim,
        n_experts=n_experts, top_k=top_k, ffn_shared=ffn_shared, ffn_expert=ffn_expert,
        max_seq_len=max_seq_len, rope_theta=rope_theta, rms_norm_eps=rms_norm_eps,
        qk_norm=bool(qk_norm), mtp_heads=mtp_heads, use_output_bias=bool(use_bias),
    )
    model = IMETransformerV4(cfg)
    pos = w_off

    def read_f32(shape):
        nonlocal pos
        n = int(np.prod(shape))
        arr = np.frombuffer(raw, dtype=np.float32, count=n, offset=pos).reshape(shape).copy()
        pos += n * 4
        return torch.from_numpy(arr)

    def read_w8(rows, cols):
        nonlocal pos
        s = np.frombuffer(raw, dtype=np.float32, count=rows, offset=pos).copy(); pos += rows * 4
        q = np.frombuffer(raw, dtype=np.int8, count=rows * cols, offset=pos).reshape(rows, cols).copy(); pos += rows * cols
        return torch.from_numpy(dequantize_w8_per_row(q, s))

    def read_q4(rows, cols):
        nonlocal pos
        ng = cols // Q4_GROUP_SIZE
        s = np.frombuffer(raw, dtype=np.float32, count=rows * ng, offset=pos).reshape(rows, ng).copy(); pos += rows * ng * 4
        p = np.frombuffer(raw, dtype=np.uint8, count=rows * (cols // 2), offset=pos).reshape(rows, cols // 2).copy(); pos += rows * (cols // 2)
        return torch.from_numpy(dequantize_q4_g32(p, s))

    read_lin = read_q4 if qmode == QUANT_Q4_G32 else read_w8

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
            if layer.is_moe:
                layer.ffn.router.weight.copy_(read_f32((n_experts, hidden_dim)))
                layer.ffn.expert_bias.copy_(read_f32((n_experts,)))
                layer.ffn.shared_expert.gate_proj.weight.copy_(read_lin(ffn_shared, hidden_dim))
                layer.ffn.shared_expert.up_proj.weight.copy_(read_lin(ffn_shared, hidden_dim))
                layer.ffn.shared_expert.down_proj.weight.copy_(read_lin(hidden_dim, ffn_shared))
                layer.ffn.w_gate.copy_(read_lin(n_experts * ffn_expert, hidden_dim).view(n_experts, ffn_expert, hidden_dim))
                layer.ffn.w_up.copy_(read_lin(n_experts * ffn_expert, hidden_dim).view(n_experts, ffn_expert, hidden_dim))
                layer.ffn.w_down.copy_(read_lin(n_experts * hidden_dim, ffn_expert).view(n_experts, hidden_dim, ffn_expert))
            else:
                layer.ffn.gate_proj.weight.copy_(read_lin(ffn_dim, hidden_dim))
                layer.ffn.up_proj.weight.copy_(read_lin(ffn_dim, hidden_dim))
                layer.ffn.down_proj.weight.copy_(read_lin(hidden_dim, ffn_dim))
        model.final_norm.weight.copy_(read_f32((hidden_dim,)))
        for norm, proj in zip(model.mtp_norms, model.mtp_projs):
            norm.weight.copy_(read_f32((hidden_dim,)))
            proj.weight.copy_(read_w8(emb_dim, hidden_dim))

    assert pos == w_off + w_len, f"Weight byte mismatch: read {pos - w_off}, expected {w_len}"
    return model, {"version": ver, "quant_mode": qmode, "tok_len": tok_len, "aux_len": aux_len}

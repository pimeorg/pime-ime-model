import math
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import IMEConfig


def fake_quant_w4_g32(w: torch.Tensor, group_size: int = 32) -> torch.Tensor:
    """Symmetric group-wise INT4 STE fake quantization matching .imebin Q4_G32 exactly."""
    orig_shape = w.shape
    out_f, in_f = orig_shape
    assert in_f % group_size == 0, f"in_features {in_f} must be divisible by {group_size}"
    wg = w.reshape(out_f, in_f // group_size, group_size)
    amax = wg.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    scale = amax / 7.0
    q = torch.clamp(torch.round(wg / scale), -8.0, 7.0)
    dq = (q * scale).reshape(orig_shape)
    return w + (dq - w).detach()


def fake_quant_w8_per_row(w: torch.Tensor) -> torch.Tensor:
    """Symmetric per-row INT8 STE fake quantization matching .imebin W8 exactly."""
    amax = w.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    scale = amax / 127.0
    q = torch.clamp(torch.round(w / scale), -127.0, 127.0)
    dq = q * scale
    return w + (dq - w).detach()


class QLinear(nn.Linear):
    """Linear layer with optional QAT fake quantization (W4 group-32 or W8 per-row)."""

    def __init__(self, in_features: int, out_features: int, bias: bool = False):
        super().__init__(in_features, out_features, bias=bias)
        self.qat_mode: str = "none"  # "none" | "w8" | "q4_g32"
        self.qat_group_size: int = 32

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight
        if self.qat_mode == "q4_g32":
            w = fake_quant_w4_g32(w, self.qat_group_size)
        elif self.qat_mode == "w8":
            w = fake_quant_w8_per_row(w)
        return F.linear(x, w, self.bias)


class QEmbedding(nn.Embedding):
    """Embedding table with optional per-row INT8 QAT fake quantization."""

    def __init__(self, num_embeddings: int, embedding_dim: int):
        super().__init__(num_embeddings, embedding_dim)
        self.qat_mode: str = "none"  # "none" | "w8"

    def quantized_weight(self) -> torch.Tensor:
        w = self.weight
        if self.qat_mode == "w8":
            w = fake_quant_w8_per_row(w)
        return w

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return F.embedding(input_ids, self.quantized_weight())


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, (x.shape[-1],), self.weight.to(x.dtype), self.eps)


def precompute_rope(max_seq_len: int, head_dim: int, theta: float = 10000.0) -> Tuple[torch.Tensor, torch.Tensor]:
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    t = torch.arange(max_seq_len, dtype=torch.float32)
    angles = torch.outer(t, freqs)
    return torch.cos(angles), torch.sin(angles)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    d2 = x.shape[-1] // 2
    x1 = x[..., :d2]
    x2 = x[..., d2:]
    y1 = x1 * cos - x2 * sin
    y2 = x1 * sin + x2 * cos
    return torch.cat([y1, y2], dim=-1)


class GQAAttention(nn.Module):
    def __init__(self, cfg: IMEConfig):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.head_dim
        self.n_rep = cfg.n_heads // cfg.n_kv_heads
        assert cfg.n_heads % cfg.n_kv_heads == 0

        self.q_proj = QLinear(cfg.hidden_dim, cfg.n_heads * cfg.head_dim, bias=False)
        self.k_proj = QLinear(cfg.hidden_dim, cfg.n_kv_heads * cfg.head_dim, bias=False)
        self.v_proj = QLinear(cfg.hidden_dim, cfg.n_kv_heads * cfg.head_dim, bias=False)
        self.o_proj = QLinear(cfg.n_heads * cfg.head_dim, cfg.hidden_dim, bias=False)

        self.qk_norm = cfg.qk_norm
        if self.qk_norm:
            self.q_norm = RMSNorm(cfg.head_dim, eps=cfg.rms_norm_eps)
            self.k_norm = RMSNorm(cfg.head_dim, eps=cfg.rms_norm_eps)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        if self.qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        new_cache = None
        if kv_cache is not None:
            k_prev, v_prev = kv_cache
            k = torch.cat([k_prev, k], dim=2)
            v = torch.cat([v_prev, v], dim=2)
            new_cache = (k, v)

        if self.n_rep > 1:
            k_exp = k.repeat_interleave(self.n_rep, dim=1)
            v_exp = v.repeat_interleave(self.n_rep, dim=1)
        else:
            k_exp, v_exp = k, v

        if attention_mask is None and kv_cache is None:
            out = F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=True)
        elif attention_mask is None and T == 1:
            out = F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=False)
        else:
            if attention_mask is None and T > 1:
                total_k = k.shape[2]
                past_k = total_k - T
                q_pos = torch.arange(past_k, total_k, device=x.device).unsqueeze(1)
                k_pos = torch.arange(total_k, device=x.device).unsqueeze(0)
                attention_mask = (k_pos <= q_pos).unsqueeze(0).unsqueeze(0)
            out = F.scaled_dot_product_attention(q, k_exp, v_exp, attn_mask=attention_mask, is_causal=False)

        out = out.transpose(1, 2).contiguous().view(B, T, self.n_heads * self.head_dim)
        return self.o_proj(out), new_cache


class SwiGLUFFN(nn.Module):
    def __init__(self, cfg: IMEConfig):
        super().__init__()
        self.gate_proj = QLinear(cfg.hidden_dim, cfg.ffn_dim, bias=False)
        self.up_proj = QLinear(cfg.hidden_dim, cfg.ffn_dim, bias=False)
        self.down_proj = QLinear(cfg.ffn_dim, cfg.hidden_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class TransformerBlock(nn.Module):
    def __init__(self, cfg: IMEConfig):
        super().__init__()
        self.attn_norm = RMSNorm(cfg.hidden_dim, eps=cfg.rms_norm_eps)
        self.attn = GQAAttention(cfg)
        self.ffn_norm = RMSNorm(cfg.hidden_dim, eps=cfg.rms_norm_eps)
        self.ffn = SwiGLUFFN(cfg)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        h, new_cache = self.attn(self.attn_norm(x), cos, sin, attention_mask=attention_mask, kv_cache=kv_cache)
        x = x + h
        x = x + self.ffn(self.ffn_norm(x))
        return x, new_cache


class IMETransformer(nn.Module):
    """
    Unified ultra-small IME Context Transformer supporting:
    - Factorized Tied Embeddings (emb_dim < hidden_dim for Student; emb_dim == hidden_dim for Teacher)
    - QK-Norm + GQA + RoPE + SwiGLU
    - Lightweight Multi-Token Prediction (MTP) heads for t+2, t+3 lookahead
    - Incremental KV-Cache + Tree Attention Masking
    - Built-in STE QAT matching .imebin Q4_G32 + W8_Emb format
    """

    def __init__(self, cfg: IMEConfig):
        super().__init__()
        self.cfg = cfg
        self.token_emb = QEmbedding(cfg.vocab_size, cfg.emb_dim)

        self.factorized = cfg.emb_dim != cfg.hidden_dim
        if self.factorized:
            self.emb_in_proj = QLinear(cfg.emb_dim, cfg.hidden_dim, bias=False)
            self.emb_out_proj = QLinear(cfg.hidden_dim, cfg.emb_dim, bias=False)
        else:
            self.emb_in_proj = None
            self.emb_out_proj = None

        self.layers = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layers)])
        self.final_norm = RMSNorm(cfg.hidden_dim, eps=cfg.rms_norm_eps)

        if cfg.use_output_bias:
            self.out_bias = nn.Parameter(torch.zeros(cfg.vocab_size))
        else:
            self.register_parameter("out_bias", None)

        self.mtp_norms = nn.ModuleList([RMSNorm(cfg.hidden_dim, eps=cfg.rms_norm_eps) for _ in range(cfg.mtp_heads)])
        self.mtp_projs = nn.ModuleList(
            [QLinear(cfg.hidden_dim, cfg.emb_dim, bias=False) for _ in range(cfg.mtp_heads)]
        )

        cos, sin = precompute_rope(cfg.max_seq_len, cfg.head_dim, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self._init_weights()

    def _init_weights(self):
        std = 0.02
        res_std = std / math.sqrt(2.0 * self.cfg.n_layers)
        nn.init.normal_(self.token_emb.weight, mean=0.0, std=std)
        if self.factorized:
            nn.init.normal_(self.emb_in_proj.weight, mean=0.0, std=std)
            nn.init.normal_(self.emb_out_proj.weight, mean=0.0, std=std)
        for layer in self.layers:
            for lin in (
                layer.attn.q_proj,
                layer.attn.k_proj,
                layer.attn.v_proj,
                layer.ffn.gate_proj,
                layer.ffn.up_proj,
            ):
                nn.init.normal_(lin.weight, mean=0.0, std=std)
            nn.init.normal_(layer.attn.o_proj.weight, mean=0.0, std=res_std)
            nn.init.normal_(layer.ffn.down_proj.weight, mean=0.0, std=res_std)
        for proj in self.mtp_projs:
            nn.init.normal_(proj.weight, mean=0.0, std=std)

    def enable_qat(self, backbone_mode: str = "q4_g32", emb_mode: str = "w8"):
        self.token_emb.qat_mode = emb_mode
        if self.factorized:
            self.emb_in_proj.qat_mode = emb_mode
            self.emb_out_proj.qat_mode = emb_mode
        for layer in self.layers:
            for lin in (
                layer.attn.q_proj,
                layer.attn.k_proj,
                layer.attn.v_proj,
                layer.attn.o_proj,
                layer.ffn.gate_proj,
                layer.ffn.up_proj,
                layer.ffn.down_proj,
            ):
                lin.qat_mode = backbone_mode
        for proj in self.mtp_projs:
            proj.qat_mode = emb_mode

    def disable_qat(self):
        self.enable_qat(backbone_mode="none", emb_mode="none")

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def project_logits(self, h: torch.Tensor, candidate_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        z = self.emb_out_proj(h) if self.factorized else h
        emb_w = self.token_emb.quantized_weight()
        if candidate_ids is not None:
            cand_w = F.embedding(candidate_ids, emb_w)
            logits = torch.einsum("...d,...kd->...k", z, cand_w)
            if self.out_bias is not None:
                logits = logits + F.embedding(candidate_ids, self.out_bias.unsqueeze(-1)).squeeze(-1)
            return logits
        return F.linear(z, emb_w, self.out_bias)

    def project_mtp_logits(self, h: torch.Tensor, head_idx: int) -> torch.Tensor:
        emb_w = self.token_emb.quantized_weight()
        z_k = self.mtp_projs[head_idx](self.mtp_norms[head_idx](h))
        return F.linear(z_k, emb_w, self.out_bias)

    def forward_hidden(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Fast causal training forward returning final normalized hidden states [B, T, hidden_dim]."""
        B, T = input_ids.shape
        device = input_ids.device
        position_ids = torch.arange(T, device=device).unsqueeze(0).expand(B, T)
        x = self.token_emb(input_ids)
        if self.factorized:
            x = self.emb_in_proj(x)
        cos = self.rope_cos[position_ids].unsqueeze(1).to(x.dtype)
        sin = self.rope_sin[position_ids].unsqueeze(1).to(x.dtype)
        for layer in self.layers:
            x, _ = layer(x, cos, sin, attention_mask=None, kv_cache=None)
        return self.final_norm(x)

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        kv_caches: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        use_cache: bool = False,
        return_mtp: bool = False,
        return_hidden: bool = False,
    ):
        B, T = input_ids.shape
        device = input_ids.device

        if position_ids is None:
            past_len = kv_caches[0][0].shape[2] if kv_caches is not None else 0
            position_ids = torch.arange(past_len, past_len + T, device=device).unsqueeze(0).expand(B, T)

        x = self.token_emb(input_ids)
        if self.factorized:
            x = self.emb_in_proj(x)

        cos = self.rope_cos[position_ids].unsqueeze(1).to(x.dtype)
        sin = self.rope_sin[position_ids].unsqueeze(1).to(x.dtype)

        if use_cache and kv_caches is None:
            kv_caches = self.init_empty_kv_caches(batch_size=B, device=device, dtype=x.dtype)

        new_caches = [] if use_cache else None
        for i, layer in enumerate(self.layers):
            layer_cache = kv_caches[i] if kv_caches is not None else None
            x, next_c = layer(x, cos, sin, attention_mask=attention_mask, kv_cache=layer_cache)
            if use_cache:
                new_caches.append(next_c)

        h = self.final_norm(x)
        logits = self.project_logits(h)

        mtp_logits = None
        if return_mtp and self.cfg.mtp_heads > 0:
            mtp_logits = [self.project_mtp_logits(h, k) for k in range(self.cfg.mtp_heads)]

        if use_cache:
            return logits, mtp_logits, new_caches
        if return_hidden:
            return logits, mtp_logits, h
        return logits, mtp_logits

    def init_empty_kv_caches(self, batch_size: int = 1, device=None, dtype=torch.float32):
        device = device or next(self.parameters()).device
        caches = []
        for _ in range(self.cfg.n_layers):
            k = torch.empty(batch_size, self.cfg.n_kv_heads, 0, self.cfg.head_dim, device=device, dtype=dtype)
            v = torch.empty(batch_size, self.cfg.n_kv_heads, 0, self.cfg.head_dim, device=device, dtype=dtype)
            caches.append((k, v))
        return caches

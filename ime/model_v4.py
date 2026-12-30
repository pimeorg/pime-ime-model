"""
IME V4 Unified Transformer supporting BOTH Dense (`IME-Mini-14M`, `IME-Mid-36M`)
AND DeepSeek-Style Fine-Grained Sparse MoE (`IME-MoE-148M-A23M`, `IME-MoE-137M-A27M`):
  - Shared SwiGLU Expert + Top-K of N Routed SwiGLU Experts
  - Aux-Loss-Free Load Balancing (dynamic per-expert router bias updated without distorting LM gradients)
    + tiny router z-loss for numerical stability in BF16
  - QK-Norm + GQA + RoPE + Tied Embeddings + Multi-Token Prediction (MTP) heads
  - Built-in exact STE QAT matching `.imebin v2` (Q4_G32 backbone/experts + W8 embedding/MTP + FP32 routers/norms)
  - Optional gradient checkpointing for 8 GB VRAM single-GPU exploration & multi-GPU DDP/FSDP training
"""

import math
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .config_v4 import BOS_ID, IMEConfigV4
from .model import QEmbedding, QLinear, RMSNorm, apply_rope, fake_quant_w4_g32, fake_quant_w8_per_row, precompute_rope


_HAS_GROUPED_MM = hasattr(F, "grouped_mm")


class _FastGroupedMM(torch.autograd.Function):
    """Zero-sync CUTLASS Grouped GEMM (`F.grouped_mm`) with contiguous backward for full torch.compile capture."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, w: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
        xc = x.contiguous()
        ctx.save_for_backward(xc, w, offs)
        return F.grouped_mm(xc, w, offs=offs)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        xc, w, offs = ctx.saved_tensors
        go = grad_out.contiguous()
        dx = F.grouped_mm(go, w.transpose(1, 2), offs=offs)
        dw = F.grouped_mm(xc.t(), go, offs=offs)
        return dx, dw, None


def engram_hash_pair(a: torch.Tensor, b: torch.Tensor, rows: int) -> torch.Tensor:
    """Bit-exact causal 2-gram hash (zero signed int64 overflow -> identical in PyTorch & C11 uint64/uint32)."""
    x = (a << 16) | b
    x = ((x ^ (x >> 16)) * 0x45D9F3B) & 0x7FFFFFFF
    x = ((x ^ (x >> 16)) * 0x45D9F3B) & 0x7FFFFFFF
    x = x ^ (x >> 16)
    return x % rows


def engram_hash_triple(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, rows: int) -> torch.Tensor:
    """Bit-exact causal 3-gram hash with independent salt (zero signed int64 overflow -> identical in PyTorch & C11)."""
    x = ((a * 0x1F123BB5) ^ (b << 16) ^ c ^ 0x27D4EB2D) & 0x7FFFFFFF
    x = ((x ^ (x >> 16)) * 0x45D9F3B) & 0x7FFFFFFF
    x = ((x ^ (x >> 16)) * 0x119DE1F3) & 0x7FFFFFFF
    x = x ^ (x >> 16)
    return x % rows


class EngramMemoryV4(nn.Module):
    """
    Shared Hashed N-gram Memory Table (2-gram + 3-gram causal lookup, PQ16 compressed in .imebin v3).
    Zero extra Transformer compute params; zero-initialized projection allows zero-shock warm-start!
    """

    def __init__(self, rows: int, dim: int, hidden_dim: int, rms_norm_eps: float = 1e-6):
        super().__init__()
        self.rows = rows
        self.dim = dim
        self.table = nn.Embedding(rows, dim)
        self.norm = RMSNorm(2 * dim, eps=rms_norm_eps)
        self.proj = QLinear(2 * dim, hidden_dim, bias=False)
        nn.init.normal_(self.table.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.proj.weight)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        # input_ids: [B, T] int64 in [0, 65535]; strictly causal (depends only on <= t)
        ids = input_ids.to(torch.int64)
        prev1 = F.pad(ids[:, :-1], (1, 0), value=BOS_ID)
        prev2 = F.pad(ids[:, :-2], (2, 0), value=BOS_ID) if ids.size(1) >= 2 else torch.full_like(ids, BOS_ID)
        idx2 = engram_hash_pair(prev1, ids, self.rows)
        idx3 = engram_hash_triple(prev2, prev1, ids, self.rows)
        feat = torch.cat([self.table(idx2), self.table(idx3)], dim=-1)
        return self.proj(self.norm(feat))


class GQAAttentionV4(nn.Module):
    def __init__(self, cfg: IMEConfigV4):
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

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        if self.qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)

        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(1, 2).contiguous().view(B, T, self.n_heads * self.head_dim)
        return self.o_proj(out)


class SwiGLUFFNV4(nn.Module):
    def __init__(self, hidden_dim: int, ffn_dim: int):
        super().__init__()
        self.gate_proj = QLinear(hidden_dim, ffn_dim, bias=False)
        self.up_proj = QLinear(hidden_dim, ffn_dim, bias=False)
        self.down_proj = QLinear(ffn_dim, hidden_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class SparseMoEFFNV4(nn.Module):
    """
    DeepSeek-V3 style Shared Expert + Fine-Grained Top-K Routed SwiGLU Experts
    with Aux-Loss-Free Load Balancing (`expert_bias` updated via running load imbalance).
    """

    def __init__(self, cfg: IMEConfigV4):
        super().__init__()
        self.hidden_dim = cfg.hidden_dim
        self.n_experts = cfg.n_experts
        self.top_k = cfg.top_k
        self.ffn_expert = cfg.ffn_expert
        self.bias_update_speed = cfg.bias_update_speed
        self.qat_mode: str = "none"

        # FP32 router (never quantized to Q4!)
        self.router = nn.Linear(cfg.hidden_dim, cfg.n_experts, bias=False)
        self.register_buffer("expert_bias", torch.zeros(cfg.n_experts, dtype=torch.float32))
        self.register_buffer("last_load_frac", torch.full((cfg.n_experts,), 1.0 / cfg.n_experts, dtype=torch.float32))

        # Always-active shared expert
        self.shared_expert = SwiGLUFFNV4(cfg.hidden_dim, cfg.ffn_shared)

        # Packed 3D expert weights for clean GPU dispatch & deterministic export:
        #   w_gate: [E, ffn_expert, hidden_dim]
        #   w_up  : [E, ffn_expert, hidden_dim]
        #   w_down: [E, hidden_dim, ffn_expert]
        self.w_gate = nn.Parameter(torch.empty(cfg.n_experts, cfg.ffn_expert, cfg.hidden_dim))
        self.w_up = nn.Parameter(torch.empty(cfg.n_experts, cfg.ffn_expert, cfg.hidden_dim))
        self.w_down = nn.Parameter(torch.empty(cfg.n_experts, cfg.hidden_dim, cfg.ffn_expert))

    def _q_weight(self, w: torch.Tensor) -> torch.Tensor:
        if self.qat_mode == "q4_g32":
            E, r, c = w.shape
            return fake_quant_w4_g32(w.reshape(E * r, c), 32).reshape(E, r, c)
        if self.qat_mode == "w8":
            E, r, c = w.shape
            return fake_quant_w8_per_row(w.reshape(E * r, c)).reshape(E, r, c)
        return w

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T, D = x.shape
        x_flat = x.reshape(-1, D)  # [N, D]
        N = x_flat.shape[0]

        # 1. Shared expert (always active)
        out_shared = self.shared_expert(x_flat)

        # 2. FP32 Router + Aux-Loss-Free bias selection
        router_logits = F.linear(x_flat.float(), self.router.weight.float())  # [N, E]
        # z-loss keeps router logits bounded in BF16 training
        z_loss = torch.logsumexp(router_logits, dim=-1).pow(2).mean()

        # Selection uses biased logits; actual gate weights use unbiased softmax over top-k!
        sel_scores = router_logits + self.expert_bias.unsqueeze(0)
        topk_idx = torch.topk(sel_scores, k=self.top_k, dim=-1).indices  # [N, K]
        topk_logits = router_logits.gather(-1, topk_idx)
        topk_weights = F.softmax(topk_logits, dim=-1).to(x.dtype)  # [N, K]

        # Track load balance (DO NOT mutate expert_bias inside forward — keeps gradient_checkpointing
        # & grad_accum 100% deterministic! Call model.update_moe_biases() once after opt.step().)
        with torch.no_grad():
            counts = torch.bincount(topk_idx.reshape(-1), minlength=self.n_experts).float()
            load_frac = counts / max(1.0, float(N * self.top_k))
            self.last_load_frac.copy_(load_frac)

        # 3. Token-grouped expert dispatch (exact, zero dropped tokens, fast on GPU!)
        wg = self._q_weight(self.w_gate).to(x.dtype)
        wu = self._q_weight(self.w_up).to(x.dtype)
        wd = self._q_weight(self.w_down).to(x.dtype)

        out_routed = torch.zeros_like(x_flat)
        flat_experts = topk_idx.reshape(-1)
        flat_weights = topk_weights.reshape(-1, 1)
        token_ids = torch.arange(N, device=x.device).unsqueeze(1).expand(N, self.top_k).reshape(-1)

        # Sort by expert ID so each expert runs one contiguous grouped GEMM
        order = torch.argsort(flat_experts)
        sorted_exp = flat_experts[order]
        sorted_tok = token_ids[order]
        sorted_w = flat_weights[order]
        sorted_x = x_flat[sorted_tok]

        if _HAS_GROUPED_MM and x.is_cuda and x.dtype in (torch.bfloat16, torch.float16):
            # Zero GPU->CPU sync! Single CUTLASS grouped_mm kernel for Gate, Up, and Down (100% torch.compile safe!)
            counts = torch.bincount(sorted_exp, minlength=self.n_experts)
            offs = counts.cumsum(0, dtype=torch.int32)
            # grouped_mm expects W of shape [E, in_dim, out_dim]; transpose(1,2) is a zero-copy view!
            gate_out = _FastGroupedMM.apply(sorted_x, wg.transpose(1, 2), offs)
            up_out = _FastGroupedMM.apply(sorted_x, wu.transpose(1, 2), offs)
            h_act = F.silu(gate_out) * up_out
            ye = _FastGroupedMM.apply(h_act, wd.transpose(1, 2), offs)
            out_sorted = ye * sorted_w
        else:
            counts_cpu = torch.bincount(sorted_exp, minlength=self.n_experts).tolist()
            offset = 0
            out_sorted = torch.empty_like(sorted_x)
            for e_idx, cnt in enumerate(counts_cpu):
                if cnt == 0:
                    continue
                xe = sorted_x[offset : offset + cnt]
                h = F.silu(F.linear(xe, wg[e_idx])) * F.linear(xe, wu[e_idx])
                ye = F.linear(h, wd[e_idx])
                out_sorted[offset : offset + cnt] = ye * sorted_w[offset : offset + cnt]
                offset += cnt

        out_routed.index_add_(0, sorted_tok, out_sorted)
        out = (out_shared + out_routed).view(B, T, D)
        return out, z_loss


class TransformerBlockV4(nn.Module):
    def __init__(self, cfg: IMEConfigV4):
        super().__init__()
        self.attn_norm = RMSNorm(cfg.hidden_dim, eps=cfg.rms_norm_eps)
        self.attn = GQAAttentionV4(cfg)
        self.ffn_norm = RMSNorm(cfg.hidden_dim, eps=cfg.rms_norm_eps)
        self.is_moe = cfg.is_moe()
        self.ffn = SparseMoEFFNV4(cfg) if self.is_moe else SwiGLUFFNV4(cfg.hidden_dim, cfg.ffn_dim)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = x + self.attn(self.attn_norm(x), cos, sin)
        if self.is_moe:
            ffn_out, z_loss = self.ffn(self.ffn_norm(x))
            return x + ffn_out, z_loss
        return x + self.ffn(self.ffn_norm(x)), x.new_zeros((), dtype=torch.float32)


class IMETransformerV4(nn.Module):
    def __init__(self, cfg: IMEConfigV4):
        super().__init__()
        self.cfg = cfg
        self.gradient_checkpointing = False
        self.token_emb = QEmbedding(cfg.vocab_size, cfg.emb_dim)

        self.factorized = cfg.emb_dim != cfg.hidden_dim
        if self.factorized:
            self.emb_in_proj = QLinear(cfg.emb_dim, cfg.hidden_dim, bias=False)
            self.emb_out_proj = QLinear(cfg.hidden_dim, cfg.emb_dim, bias=False)
        else:
            self.emb_in_proj = None
            self.emb_out_proj = None

        self.engram = (
            EngramMemoryV4(cfg.engram_rows, cfg.engram_dim, cfg.hidden_dim, cfg.rms_norm_eps)
            if cfg.engram_rows > 0
            else None
        )

        self.layers = nn.ModuleList([TransformerBlockV4(cfg) for _ in range(cfg.n_layers)])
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
            for lin in (layer.attn.q_proj, layer.attn.k_proj, layer.attn.v_proj):
                nn.init.normal_(lin.weight, mean=0.0, std=std)
            nn.init.normal_(layer.attn.o_proj.weight, mean=0.0, std=res_std)
            if layer.is_moe:
                nn.init.normal_(layer.ffn.router.weight, mean=0.0, std=0.01)
                nn.init.normal_(layer.ffn.shared_expert.gate_proj.weight, mean=0.0, std=std)
                nn.init.normal_(layer.ffn.shared_expert.up_proj.weight, mean=0.0, std=std)
                nn.init.normal_(layer.ffn.shared_expert.down_proj.weight, mean=0.0, std=res_std)
                nn.init.normal_(layer.ffn.w_gate, mean=0.0, std=std)
                nn.init.normal_(layer.ffn.w_up, mean=0.0, std=std)
                nn.init.normal_(layer.ffn.w_down, mean=0.0, std=res_std)
            else:
                nn.init.normal_(layer.ffn.gate_proj.weight, mean=0.0, std=std)
                nn.init.normal_(layer.ffn.up_proj.weight, mean=0.0, std=std)
                nn.init.normal_(layer.ffn.down_proj.weight, mean=0.0, std=res_std)
        for proj in self.mtp_projs:
            nn.init.normal_(proj.weight, mean=0.0, std=std)
        if self.engram is not None:
            nn.init.normal_(self.engram.table.weight, mean=0.0, std=std)
            nn.init.zeros_(self.engram.proj.weight)

    def enable_qat(self, backbone_mode: str = "q4_g32", emb_mode: str = "w8", edge_layers_w8: Optional[bool] = None):
        if edge_layers_w8 is None:
            edge_layers_w8 = bool(self.cfg.edge_layers_w8)
        self.token_emb.qat_mode = emb_mode
        if self.factorized:
            self.emb_in_proj.qat_mode = emb_mode
            self.emb_out_proj.qat_mode = emb_mode
        if self.engram is not None:
            self.engram.proj.qat_mode = emb_mode
        n_l = len(self.layers)
        for li, layer in enumerate(self.layers):
            l_mode = emb_mode if (edge_layers_w8 and (li == 0 or li == n_l - 1)) else backbone_mode
            for lin in (layer.attn.q_proj, layer.attn.k_proj, layer.attn.v_proj, layer.attn.o_proj):
                lin.qat_mode = l_mode
            if layer.is_moe:
                layer.ffn.qat_mode = l_mode
                for lin in (
                    layer.ffn.shared_expert.gate_proj,
                    layer.ffn.shared_expert.up_proj,
                    layer.ffn.shared_expert.down_proj,
                ):
                    lin.qat_mode = l_mode
            else:
                for lin in (layer.ffn.gate_proj, layer.ffn.up_proj, layer.ffn.down_proj):
                    lin.qat_mode = l_mode
        for proj in self.mtp_projs:
            proj.qat_mode = emb_mode

    def num_parameters(self, include_engram: bool = False) -> int:
        if include_engram:
            return sum(p.numel() for p in self.parameters())
        return sum(p.numel() for n, p in self.named_parameters() if not n.startswith("engram.table"))

    def project_logits(self, h: torch.Tensor) -> torch.Tensor:
        z = self.emb_out_proj(h) if self.factorized else h
        return F.linear(z, self.token_emb.quantized_weight(), self.out_bias)

    def project_mtp_logits(self, h: torch.Tensor, head_idx: int) -> torch.Tensor:
        z_k = self.mtp_projs[head_idx](self.mtp_norms[head_idx](h))
        return F.linear(z_k, self.token_emb.quantized_weight(), self.out_bias)

    def forward_hidden(self, input_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T = input_ids.shape
        pos = torch.arange(T, device=input_ids.device).unsqueeze(0).expand(B, T)
        x = self.token_emb(input_ids)
        if self.factorized:
            x = self.emb_in_proj(x)
        if self.engram is not None:
            x = x + self.engram(input_ids)
        cos = self.rope_cos[pos].unsqueeze(1).to(x.dtype)
        sin = self.rope_sin[pos].unsqueeze(1).to(x.dtype)

        z_loss_total = x.new_zeros((), dtype=torch.float32)
        for layer in self.layers:
            if self.gradient_checkpointing and self.training:
                x, zl = checkpoint(layer, x, cos, sin, use_reentrant=False)
            else:
                x, zl = layer(x, cos, sin)
            z_loss_total = z_loss_total + zl

        return self.final_norm(x), z_loss_total / max(1, len(self.layers))

    @torch.no_grad()
    def update_moe_biases(self, speed_scale: float = 1.0):
        """DeepSeek-V3 Aux-Loss-Free bias update: called once per optimizer step (safe with grad_ckpt & DDP!)."""
        if not self.cfg.is_moe() or speed_scale <= 0.0:
            return
        ddp_active = torch.distributed.is_available() and torch.distributed.is_initialized()
        for layer in self.layers:
            ffn = layer.ffn
            if ffn.bias_update_speed <= 0.0:
                continue
            lf = ffn.last_load_frac.clone()
            if ddp_active:
                torch.distributed.all_reduce(lf, op=torch.distributed.ReduceOp.AVG)
            target = 1.0 / ffn.n_experts
            delta = torch.sign(target - lf) * (ffn.bias_update_speed * speed_scale)
            ffn.expert_bias.add_(delta).clamp_(-2.5, 2.5)

    def moe_load_stats(self) -> Optional[dict]:
        if not self.cfg.is_moe():
            return None
        max_loads = []
        min_loads = []
        for layer in self.layers:
            lf = layer.ffn.last_load_frac
            max_loads.append(float(lf.max().item()))
            min_loads.append(float(lf.min().item()))
        ideal = 1.0 / self.cfg.n_experts
        return {
            "ideal": round(ideal, 4),
            "avg_max_load": round(sum(max_loads) / len(max_loads), 4),
            "avg_min_load": round(sum(min_loads) / len(min_loads), 4),
        }

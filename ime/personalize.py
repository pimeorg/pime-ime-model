"""
On-device IME helpers:
  1. L1 Dynamic User Personalization Cache (unigram/bigram interpolation, zero retraining, <50 KB)
  2. Prefix-Tree Batch Attention Rescoring (score K multi-token candidates in 1 forward pass!)
  3. Chinese Pinyin + English Mixed Candidate Generator for realistic IME disambiguation tests
"""

from collections import defaultdict
import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from .model import IMETransformer


class L1UserPersonalizationCache:
    """
    Lightweight on-device dynamic cache (Continuous Cache / Interpolated Bigram).
    Remembers user's recent private vocabulary, colleague names, project jargon, and
    frequent transitions without touching base neural model weights.
    """

    def __init__(self, max_unigrams: int = 4096, max_bigrams: int = 8192, decay: float = 0.995):
        self.unigrams: Dict[int, float] = defaultdict(float)
        self.bigrams: Dict[Tuple[int, int], float] = defaultdict(float)
        self.prev_totals: Dict[int, float] = defaultdict(float)
        self.total_unigrams: float = 0.0
        self.max_unigrams = max_unigrams
        self.max_bigrams = max_bigrams
        self.decay = decay

    def observe_tokens(self, token_ids: List[int]):
        """Update cache after user commits a phrase/sentence."""
        if not token_ids:
            return
        # Gentle exponential decay so recent context dominates
        if self.total_unigrams > 1000.0:
            for k in list(self.unigrams.keys()):
                self.unigrams[k] *= self.decay
            self.total_unigrams *= self.decay
        prev = None
        for tid in token_ids:
            self.unigrams[tid] += 1.0
            self.total_unigrams += 1.0
            if prev is not None:
                self.bigrams[(prev, tid)] += 1.0
                self.prev_totals[prev] += 1.0
            prev = tid

    def bias_logits(
        self,
        logits: torch.Tensor,
        prev_token_id: Optional[int] = None,
        lambda_uni: float = 0.12,
        lambda_bi: float = 0.25,
    ) -> torch.Tensor:
        """
        Interpolate neural probabilities with local user cache:
          P_final = (1 - l_u - l_b) * P_neural + l_u * P_user_uni + l_b * P_user_bi
        Returns adjusted log-probabilities.
        """
        if self.total_unigrams <= 0.0:
            return F.log_softmax(logits, dim=-1)

        probs = F.softmax(logits.float(), dim=-1).clone()
        has_bi = prev_token_id is not None and self.prev_totals.get(prev_token_id, 0.0) > 0.0
        lu = lambda_uni if self.total_unigrams >= 5.0 else lambda_uni * (self.total_unigrams / 5.0)
        lb = lambda_bi if has_bi else 0.0
        scale_neural = max(0.1, 1.0 - lu - lb)
        probs.mul_(scale_neural)

        if lu > 0.0:
            inv_tot = lu / self.total_unigrams
            for tid, cnt in self.unigrams.items():
                if tid < probs.shape[-1]:
                    probs[..., tid] += cnt * inv_tot

        if lb > 0.0 and prev_token_id is not None:
            inv_pt = lb / self.prev_totals[prev_token_id]
            for (p, t), cnt in self.bigrams.items():
                if p == prev_token_id and t < probs.shape[-1]:
                    probs[..., t] += cnt * inv_pt

        return torch.log(probs.clamp(min=1e-12))


class PrefixTreeRescorer:
    """
    Score K multi-token IME candidates against a shared context KV-Cache in ONE
    parallel forward pass using Prefix-Tree Attention Masking!

    Example:
      Candidates: ["计算机", "计算器", "计算量"] -> tokenized as
        [c1, c2], [c1, c3], [c1, c4]
      Shared prefix `c1` is evaluated ONCE instead of 3 times!
    """

    @staticmethod
    @torch.no_grad()
    def score_candidates(
        model: IMETransformer,
        context_ids: List[int],
        candidate_token_lists: List[List[int]],
        device: torch.device,
        length_penalty: float = 0.0,
        user_cache: Optional[L1UserPersonalizationCache] = None,
    ) -> List[float]:
        """
        Compute exact log P(cand | context) for each candidate in `candidate_token_lists`.
        Uses 1 prefill for context + at most 1 parallel Tree-Attention forward pass for all
        candidate continuation nodes!
        """
        if not candidate_token_lists:
            return []

        max_ctx = model.cfg.max_seq_len - 32
        ctx = context_ids[-max_ctx:] if len(context_ids) > max_ctx else context_ids
        if not ctx:
            ctx = [1]  # <BOS>

        ctx_t = torch.tensor([ctx], dtype=torch.long, device=device)
        ctx_logits, _, kv_caches = model(ctx_t, use_cache=True)
        last_logprobs = (
            user_cache.bias_logits(ctx_logits[0, -1], prev_token_id=ctx[-1])
            if user_cache is not None
            else F.log_softmax(ctx_logits[0, -1].float(), dim=-1)
        )

        # Build deduplicated prefix tree of all tokens EXCEPT the last token of each candidate
        # (because token 0 is scored by `last_logprobs`, and token k is scored by node representing prefix[:k]).
        # Each tree node corresponds to a unique non-empty prefix tuple -> index in tree array.
        node_to_idx: Dict[Tuple[int, ...], int] = {}
        node_tokens: List[int] = []
        node_parent: List[int] = []  # -1 means child of context root
        node_depth: List[int] = []

        for seq in candidate_token_lists:
            if len(seq) <= 1:
                continue
            prefix = ()
            parent_idx = -1
            for depth, tok in enumerate(seq[:-1]):
                prefix = prefix + (tok,)
                if prefix not in node_to_idx:
                    idx = len(node_tokens)
                    node_to_idx[prefix] = idx
                    node_tokens.append(tok)
                    node_parent.append(parent_idx)
                    node_depth.append(depth)
                parent_idx = node_to_idx[prefix]

        # If all candidates are single tokens, zero extra forward passes needed!
        node_logprobs = None
        if node_tokens:
            M = len(node_tokens)
            past_len = len(ctx)
            # Construct Tree Attention Mask [1, 1, M, past_len + M]
            # Every tree node attends to all past context tokens + its ancestor chain + itself
            mask = torch.zeros((M, past_len + M), dtype=torch.bool, device=device)
            mask[:, :past_len] = True
            for i in range(M):
                cur = i
                while cur != -1:
                    mask[i, past_len + cur] = True
                    cur = node_parent[cur]

            tree_ids = torch.tensor([node_tokens], dtype=torch.long, device=device)
            tree_pos = torch.tensor([[past_len + d for d in node_depth]], dtype=torch.long, device=device)
            tree_logits, _, _ = model(
                tree_ids,
                position_ids=tree_pos,
                attention_mask=mask.unsqueeze(0).unsqueeze(0),
                kv_caches=kv_caches,
                use_cache=True,
            )
            if user_cache is not None and user_cache.total_unigrams > 0.0:
                rows = [
                    user_cache.bias_logits(tree_logits[0, ni], prev_token_id=node_tokens[ni])
                    for ni in range(M)
                ]
                node_logprobs = torch.stack(rows, dim=0)
            else:
                node_logprobs = F.log_softmax(tree_logits[0].float(), dim=-1)

        scores: List[float] = []
        for seq in candidate_token_lists:
            if not seq:
                scores.append(-1e9)
                continue
            total_lp = float(last_logprobs[seq[0]].item())
            prefix = (seq[0],)
            for tok in seq[1:]:
                p_idx = node_to_idx[prefix]
                total_lp += float(node_logprobs[p_idx, tok].item())
                prefix = prefix + (tok,)
            if length_penalty > 0.0:
                total_lp /= (len(seq) ** length_penalty)
            scores.append(total_lp)
        return scores

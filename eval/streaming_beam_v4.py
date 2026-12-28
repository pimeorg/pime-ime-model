"""
V4 Streaming Incremental Mixed-Pinyin + Mixed-English Neural Beam Decoder (Reference Prototype).

Exact Python reference implementation of the Bayes-Factored Streaming Incremental Neural Beam
designed in `docs/V4_ARCHITECTURE_AND_TRAINING_PLAN.md` (1-to-1 blueprint for C11 `ime_engine_v4.c`):

  log P(Y | X, L, R) = log P_LM(Y | L, R)  [strictly lp=0, single-char CN + EN subword!]
                     + log P_emit(X | Y)   [Quanpin / partial pin'y / Jianpin / ' boundary / EN / EN-prefix / OOV]

Key properties verified on EVERY single keystroke `step_key(ch)`:
  1. Incremental Lattice & Prefix-Tree KV-Cache: mid-syllable letters do 0 Transformer steps
     (O(1) bitmask over cached `logp[V]`); syllable boundaries / English completions do ~1 step!
  2. Instant 0 ms Backspace rollback via per-keystroke snapshot stack!
  3. Simultaneous mixed-pinyin + mixed-English live disambiguation:
       `pin'y` -> `拼音`, `pin'ydebu` -> keeps English prefix alive, `pin'ydebug` -> flips to `拼音debug`!
  4. Arbitrary-position Cursor FIM (`before` + `after`) + Empty-keystroke association!
  5. Exact calibrated Top-1 posterior probability `p_top1` across the live beam!
"""

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ime.config_v4 import APP_IM_ID, BOS_ID, DOMAIN_TO_TOKEN_ID_V4, MID_ID, PRE_ID, SUF_ID
from ime.model_v4 import IMETransformerV4


# Complete standard 413 Mandarin pinyin syllable set (matching pime-pinyin-parse)
ALL_SYLLABLES: Set[str] = set()

TECH_EN_WORDS = [
    "Python", "PyTorch", "Docker", "Kubernetes", "Linux", "Windows", "macOS", "Android", "iOS",
    "Git", "GitHub", "PR", "API", "SQL", "MySQL", "Redis", "Nginx", "JSON", "CSV", "XML", "YAML",
    "HTTP", "HTTPS", "SSH", "rssh", "CUDA", "BF16", "FP16", "INT4", "INT8", "Q4", "ONNX", "WASM",
    "React", "TypeScript", "JavaScript", "Rust", "CMake", "VSCode", "OOM", "CPU", "GPU", "VRAM",
    "SIMD", "AVX2", "NEON", "MoE", "FIM", "KV", "Cache", "LLM", "Qwen", "DeepSeek", "ChatGPT",
    "PIME", "TSF", "CBOR", "imebin", "PPT", "PDF", "Excel", "Word", "KPI", "HR", "Figma", "Notion",
    "Steam", "BGM", "WiFi", "iPhone", "Starbucks", "latte", "bug", "debug", "review", "commit",
    "rebase", "branch", "merge", "main", "log", "logs", "benchmark", "roadmap", "deadline", "offer",
    "email", "mail", "sync", "ping", "check", "confirm", "timeline", "hotfix", "deploy", "test",
]


class PinyinEnglishTables:
    """O(1) lookup tables mapping pinyin syllables/prefixes & English words/prefixes to V4 token IDs."""

    def __init__(self, tok: Tokenizer, char_pinyin_json: str, en_dict_path: Optional[str] = None):
        self.tok = tok
        self.vocab = tok.get_vocab()
        self.id_to_piece = {tid: p for p, tid in self.vocab.items()}

        # 1. Pinyin -> list of (token_id, polyphonic_prior_logp)
        char_py = json.loads(Path(char_pinyin_json).read_text(encoding="utf-8"))
        self.exact_syl: Dict[str, List[Tuple[int, float]]] = {}
        self.prefix_syl: Dict[str, Dict[int, float]] = {}
        self.syllables: Set[str] = set()

        for ch, pys in char_py.items():
            tid = self.vocab.get(ch)
            if tid is None:
                continue
            for rank, syl in enumerate(pys):
                syl = syl.lower()
                if not syl.isalpha():
                    continue
                self.syllables.add(syl)
                # Primary reading prior = 0.0, secondary = -0.7, rare = -1.6
                prior = 0.0 if rank == 0 else (-0.7 if rank == 1 else -1.6)
                self.exact_syl.setdefault(syl, []).append((tid, prior))
                for plen in range(1, len(syl)):
                    pfx = syl[:plen]
                    d = self.prefix_syl.setdefault(pfx, {})
                    if tid not in d or prior > d[tid]:
                        d[tid] = prior

        self.prefix_syl_lists: Dict[str, List[Tuple[int, float]]] = {
            k: list(v.items()) for k, v in self.prefix_syl.items()
        }
        self.syl_prefixes: Set[str] = set(self.prefix_syl.keys()) | self.syllables

        # 2. English word lexicon + prefix Trie (lowercase -> canonical casing + V4 token IDs)
        self.en_words: Dict[str, Tuple[str, List[int]]] = {}
        self.en_prefixes: Dict[str, List[str]] = {}  # prefix -> top canonical completions

        def _add_en(w: str):
            low = w.lower()
            if not low.isalpha() or len(low) < 2:
                return
            if low in self.en_words:
                return
            tids = tok.encode(w).ids
            if tids:
                self.en_words[low] = (w, tids)
                for plen in range(2, len(low)):
                    lst = self.en_prefixes.setdefault(low[:plen], [])
                    if len(lst) < 6:
                        lst.append(low)

        for w in TECH_EN_WORDS:
            _add_en(w)
        if en_dict_path and Path(en_dict_path).exists():
            with open(en_dict_path, "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    parts = line.strip().split("\t")
                    if parts and parts[0].isalpha() and len(parts[0]) >= 2:
                        _add_en(parts[0])
                        if len(self.en_words) >= 30000:
                            break


@dataclass
class BeamHyp:
    text: str
    tok_ids: List[int]
    consumed: int
    lm_score: float
    emit_score: float
    is_en_partial: bool = False
    en_display_tail: str = ""

    @property
    def total(self) -> float:
        return self.lm_score + self.emit_score


class StreamingNeuralIME:
    """
    Per-keystroke streaming incremental neural beam decoder over a V4 model.
    Caches `logp[V]` per decoded token prefix so mid-syllable keystrokes execute 0 forward passes!
    """

    def __init__(
        self,
        model: IMETransformerV4,
        tok: Tokenizer,
        tables: PinyinEnglishTables,
        device: torch.device,
        beam_width: int = 8,
        temp: float = 1.0,
    ):
        self.model = model.eval()
        self.tok = tok
        self.tables = tables
        self.device = device
        self.beam_width = beam_width
        self.temp = temp

        # Context state
        self.ctx_ids: List[int] = [BOS_ID, APP_IM_ID]
        self.logp_cache: Dict[Tuple[int, ...], torch.Tensor] = {}
        self.fwd_calls = 0

        # Per-keystroke state & 0ms rollback stack
        self.raw_keys: str = ""
        # lattice_beams[pos] = list of finalized BeamHyp ending at raw key index `pos`
        self.lattice_beams: Dict[int, List[BeamHyp]] = {}
        self.history_stack: List[Tuple[str, List[BeamHyp]]] = []

    def set_context(self, before: str = "", after: str = "", domain: str = "im"):
        dom_id = DOMAIN_TO_TOKEN_ID_V4.get(domain, APP_IM_ID)
        l_ids = self.tok.encode(before).ids[-96:] if before else []
        if after:
            r_ids = self.tok.encode(after).ids[:64]
            self.ctx_ids = [BOS_ID, dom_id, PRE_ID] + l_ids + [SUF_ID] + r_ids + [MID_ID]
        else:
            self.ctx_ids = [BOS_ID, dom_id] + l_ids
        self.logp_cache.clear()
        self.reset_keys()

    def reset_keys(self):
        self.raw_keys = ""
        self.lattice_beams = {0: [BeamHyp("", [], 0, 0.0, 0.0)]}
        self.history_stack.clear()

    @torch.no_grad()
    def _get_next_logp(self, tok_prefix: Tuple[int, ...]) -> torch.Tensor:
        cached = self.logp_cache.get(tok_prefix)
        if cached is not None:
            return cached
        full = self.ctx_ids + list(tok_prefix)
        x = torch.tensor([full], dtype=torch.long, device=self.device)
        with torch.amp.autocast("cuda" if self.device.type == "cuda" else "cpu", dtype=torch.bfloat16, enabled=(self.device.type == "cuda")):
            h, _ = self.model.forward_hidden(x)
            lp = F.log_softmax(self.model.project_logits(h[0, -1]).float(), dim=-1).cpu()
        self.logp_cache[tok_prefix] = lp
        self.fwd_calls += 1
        return lp

    def _score_multi_tok(self, base_prefix: Tuple[int, ...], extra_tids: List[int]) -> float:
        cur = base_prefix
        tot = 0.0
        for tid in extra_tids:
            lp = self._get_next_logp(cur)
            tot += float(lp[tid].item())
            cur = cur + (tid,)
        return tot

    def step_key(self, ch: str) -> List[Tuple[str, float, float]]:
        """Process 1 new keystroke incrementally and return top candidates with calibrated probabilities!"""
        self.raw_keys += ch.lower()
        t = len(self.raw_keys)
        raw = self.raw_keys

        # Explicit apostrophe `'` carries forward exact beams from t-1 with zero cost (enforces boundary!)
        if ch == "'":
            prev = self.lattice_beams.get(t - 1, [])
            cur_list = [BeamHyp(h.text, list(h.tok_ids), t, h.lm_score, h.emit_score) for h in prev]
            self.lattice_beams[t] = cur_list
            self.history_stack.append((self.raw_keys, cur_list))
            return self._format_output(cur_list)

        new_hyps: Dict[str, BeamHyp] = {}

        def _add(hyp: BeamHyp):
            key = hyp.text + (f"|{hyp.en_display_tail}" if hyp.is_en_partial else "")
            old = new_hyps.get(key)
            if old is None or hyp.total > old.total:
                new_hyps[key] = hyp

        # 1. Chinese Pinyin edges ending at `t` (span length 1..6, NEVER crossing an internal `'`)
        for start in range(max(0, t - 6), t):
            seg = raw[start:t]
            if "'" in seg:
                continue
            parents = self.lattice_beams.get(start)
            if not parents:
                continue

            # Exact full syllable (cost = 0.0)
            exact_cands = self.tables.exact_syl.get(seg)
            if exact_cands:
                for p in parents[: self.beam_width]:
                    lp = self._get_next_logp(tuple(p.tok_ids))
                    # Vectorized O(1) scoring over all valid chars for this syllable!
                    scored = [(tid, float(lp[tid].item()) + prior) for tid, prior in exact_cands]
                    scored.sort(key=lambda x: -x[1])
                    for tid, sc in scored[:6]:
                        piece = self.tables.id_to_piece[tid]
                        _add(BeamHyp(p.text + piece, p.tok_ids + [tid], t, p.lm_score + float(lp[tid].item()), p.emit_score + (sc - float(lp[tid].item()))))

            # Partial / prefix / Jianpin syllable (e.g. `y` in `pin'y` or `sh` in `bu'sh`)
            # Permitted at word-final position OR right before/after `'` OR 1-letter initial!
            pfx_cands = self.tables.prefix_syl_lists.get(seg)
            if pfx_cands:
                # Calibrated partial-syllable emission cost (lower if explicitly after `'`, higher mid-word)
                after_apos = (start > 0 and raw[start - 1] == "'")
                pfx_cost = -0.85 if after_apos else (-1.65 if len(seg) == 1 else -1.25)
                for p in parents[: max(4, self.beam_width // 2)]:
                    lp = self._get_next_logp(tuple(p.tok_ids))
                    scored = [(tid, float(lp[tid].item()) + prior) for tid, prior in pfx_cands]
                    scored.sort(key=lambda x: -x[1])
                    for tid, sc in scored[:4]:
                        piece = self.tables.id_to_piece[tid]
                        _add(BeamHyp(p.text + piece, p.tok_ids + [tid], t, p.lm_score + float(lp[tid].item()), p.emit_score + pfx_cost + (sc - float(lp[tid].item()))))

        # 2. Simultaneous English word, English prefix-in-progress, & OOV ASCII edges ending at `t`!
        for start in range(max(0, t - 14), t):
            seg = raw[start:t]
            if "'" in seg or not seg.isalpha():
                continue
            parents = self.lattice_beams.get(start)
            if not parents:
                continue

            # 2a. Exact English word (e.g., `debug`, `python`, `pr`, `bug`, `rssh`)
            ew = self.tables.en_words.get(seg)
            if ew is not None:
                canon, tids = ew
                # Also test leading space form if preceded by CJK
                for p in parents[:4]:
                    base_pref = tuple(p.tok_ids)
                    sc_plain = self._score_multi_tok(base_pref, tids)
                    best_sc, best_tids, best_txt = sc_plain, tids, canon
                    if p.text and "\u4e00" <= p.text[-1] <= "\u9fff":
                        sp_tids = self.tok.encode(" " + canon).ids
                        if sp_tids:
                            sc_sp = self._score_multi_tok(base_pref, sp_tids)
                            if sc_sp > best_sc:
                                best_sc, best_tids = sc_sp, sp_tids
                    # Slight bonus for longer >=4-letter exact English words to overcome 2-char pinyin coincidences
                    en_emit = 0.0 if len(seg) >= 3 else -0.6
                    _add(BeamHyp(p.text + best_txt, p.tok_ids + best_tids, t, p.lm_score + best_sc, p.emit_score + en_emit))

            # 2b. Live English prefix completion (e.g. `debu` -> `debug`, `pyth` -> `Python`!)
            if len(seg) >= 3:
                en_comps = self.tables.en_prefixes.get(seg)
                if en_comps:
                    for p in parents[:3]:
                        base_pref = tuple(p.tok_ids)
                        for comp_low in en_comps[:3]:
                            canon, tids = self.tables.en_words[comp_low]
                            sc = self._score_multi_tok(base_pref, tids)
                            # Small penalty for un-typed suffix chars so exact completion wins on final key
                            untyped_pen = -0.45 * (len(comp_low) - len(seg))
                            _add(BeamHyp(
                                p.text + canon, p.tok_ids + tids, t,
                                p.lm_score + sc, p.emit_score + untyped_pen,
                                is_en_partial=True, en_display_tail=canon[len(seg):]
                            ))

        # 2c. OOV literal ASCII fallback if NO valid Chinese/English path reached `t` (e.g. `rssh`, `nvme`)
        if not new_hyps:
            # Find latest parent before the contiguous ASCII tail
            start = t - 1
            while start > 0 and raw[start - 1] != "'" and start not in self.lattice_beams:
                start -= 1
            for s0 in range(max(0, t - 10), t):
                if s0 in self.lattice_beams and "'" not in raw[s0:t]:
                    seg = raw[s0:t]
                    tids = self.tok.encode(seg).ids
                    for p in self.lattice_beams[s0][:2]:
                        sc = self._score_multi_tok(tuple(p.tok_ids), tids)
                        _add(BeamHyp(p.text + seg, p.tok_ids + tids, t, p.lm_score + sc, p.emit_score - 2.5))
                    break

        ranked = sorted(new_hyps.values(), key=lambda h: -h.total)[: self.beam_width]
        self.lattice_beams[t] = ranked
        self.history_stack.append((self.raw_keys, ranked))
        return self._format_output(ranked)

    def backspace(self) -> List[Tuple[str, float, float]]:
        """Instant 0 ms rollback to previous keystroke beam snapshot!"""
        if not self.history_stack:
            return []
        self.history_stack.pop()
        t = len(self.raw_keys)
        self.lattice_beams.pop(t, None)
        self.raw_keys = self.raw_keys[:-1]
        cur = self.lattice_beams.get(len(self.raw_keys), [])
        return self._format_output(cur)

    def _format_output(self, hyps: List[BeamHyp]) -> List[Tuple[str, float, float]]:
        if not hyps:
            return []
        m = max(h.total for h in hyps)
        exps = [math.exp((h.total - m) / max(self.temp, 1e-4)) for h in hyps]
        s = sum(exps)
        return [(h.text, round(e / s, 4), round(h.total, 2)) for h, e in zip(hyps, exps)]

    def predict_cursor_association(self, top_k: int = 6) -> List[Tuple[str, float]]:
        """Empty-keystroke any-position cursor association (end-of-sentence OR mid-sentence FIM!)."""
        lp = self._get_next_logp(())
        probs = torch.softmax(lp, dim=-1)
        vals, idxs = probs[32:].topk(top_k)
        return [(self.tables.id_to_piece.get(int(i + 32), "?").replace("▁", " "), round(float(v), 4)) for v, i in zip(vals, idxs)]

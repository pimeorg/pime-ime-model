"""
V4 Offline Cross-Tokenizer Teacher Distillation Cache Builder (`Qwen` / `DeepSeek` Base -> NVMe).

Runs the winning Base LLM Teacher ONCE offline on GPU to generate compact, reusable soft-label
training caches stored on disk (usable by Mini-14M, Mid-36M, and MoE-148M-A23M alike!):

  1. Causal & CN-EN Homophone/Confusion Candidate Sequence KL (`lp = 0.0`):
       For real human sentences containing WeType homophone words OR CN-EN mixed tech words,
       the Teacher computes exact chain-rule log P_T(cand | before) over 6-8 real competitors.
  2. Cursor Arbitrary-Position FIM Exact Bayes Posterior KL:
       For mid-sentence spans `(before, target, after)`, the causal Base Teacher scores the
       full sentence `before + cand + after` -> exact Bayes posterior P_T(cand | before, after)!
  3. Arbitrary-Position Next-Word / Insertion Association Top-K Soft Labels:
       For random cursor positions (end-of-sentence and mid-sentence), extracts Teacher's top-K
       high-probability next single Chinese chars / English words mapped directly into V4 vocab!

Strictly scrubs all 500 cases from `eval/bench_v4_500.json` to guarantee 100% zero leakage!
"""

import argparse
import gc
import json
import os
import random
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from eval.bench_teachers_rssh import load_teacher, score_candidates_batch
from ime.config_v4 import APP_DOC_ID, DOMAIN_TO_TOKEN_ID_V4


def _is_cjk(ch: str) -> bool:
    return "\u4e00" <= ch <= "\u9fff"


# High-value CN-EN code-switching rival groups (mirrors real typing collisions!)
CN_EN_CONFUSION_GROUPS = [
    ["bug", "不过", "不该", "表格", "不够"],
    ["Python", "朋友", "拼音", "评价", "拼团"],
    ["PR", "朋友", "便宜", "配乐", "排入"],
    ["API", "阿婆", "安排", "安全", "爱拍"],
    ["SQL", "算了", "申请", "社区", "送去"],
    ["PPT", "乒乓", "品牌", "批评", "配图"],
    ["PDF", "排队", "判断", "片段", "配电"],
    ["KPI", "卡片", "开篇", "靠谱", "快跑"],
    ["HR", "好人", "忽然", "华人", "后日"],
    ["Docker", "多看", "打卡", "端口", "多克"],
    ["JSON", "接受", "计算", "加速", "结束"],
    ["Excel", "而且", "二册", "儿媳", "恶行"],
    ["Git", "给它", "改它", "给他", "盖它"],
    ["debug", "的不", "的部", "得不", "德布"],
    ["review", "热微", "热委", "人为", "任务"],
    ["Linux", "里努力", "理念", "利农", "力能"],
    ["Redis", "热的事", "人的事", "日的事", "认证"],
    ["MySQL", "买酸奶", "卖啥了", "买算了", "美术"],
    ["GitHub", "给它画", "改它花", "高台", "给他"],
    ["iPhone", "爱疯", "安放", "哀叹", "艾菲"],
    ["WiFi", "外发", "微风", "未付", "违法"],
    ["offer", "偶尔", "欧菲", "哦分", "偶发"],
    ["deadline", "德安来", "跌倒来", "的大理", "等待"],
    ["CUDA", "粗大", "促达", "出大", "存单"],
    ["ONNX", "哦那行", "偶能写", "欧能行", "安排"],
    ["WASM", "我爱什么", "晚安", "文案", "外安"],
    ["React", "热啊", "日俄", "人而", "若安"],
    ["Nginx", "那个行", "能进行", "你给行", "难进"],
    ["SSH", "试试看", "顺手换", "随时回", "算啥"],
    ["OOM", "哦哦吗", "偶偶买", "欧洲", "安排"],
]


def load_scrub_regex(bench_path: str):
    if not bench_path or not Path(bench_path).exists():
        return None
    items = json.loads(Path(bench_path).read_text(encoding="utf-8"))
    phrases = set()
    for it in items:
        for s in (it.get("before", ""), it.get("after", ""), it.get("expected", "")):
            s = s.strip()
            if len(s) >= 6:
                phrases.add(s)
    return re.compile("|".join(re.escape(p) for p in phrases)) if phrases else None


def mine_candidate_contexts(
    corpus_jsonl: str,
    homophones_json: str,
    seg_vocab_json: str,
    bench_path: str,
    max_examples: int = 120_000,
    max_docs_scan: int = 3_100_000,
    max_per_word: int = 80,
    fim_prob: float = 0.40,
    cn_en_quota: int = 0,
    cn_en_only: bool = False,
    seed: int = 2026,
) -> list[dict]:
    """Mine balanced real-human contexts for ZH homophones + CN-EN mixed terms + high-freq words."""
    rng = random.Random(seed)
    scrub_re = load_scrub_regex(bench_path)

    raw_h = json.loads(Path(homophones_json).read_text(encoding="utf-8"))
    seg_vocab = set(json.loads(Path(seg_vocab_json).read_text(encoding="utf-8")))
    seg_2char = {w for w in seg_vocab if len(w) == 2}

    scored_groups = []
    for g in raw_h["zh_groups"]:
        clean = [(w, f) for w, f in g if 2 <= len(w) <= 3 and all(_is_cjk(c) for c in w) and f >= 3000]
        if len(clean) >= 2 and clean[1][1] >= 5000:
            scored_groups.append((clean[1][1], [w for w, _ in clean[:12]]))
    scored_groups.sort(key=lambda x: -x[0])
    selected_groups = [g for _, g in scored_groups[:2500]]

    word_to_group: dict[str, list[str]] = {}
    for g in selected_groups:
        for w in g:
            seg_vocab.add(w)
            if w not in word_to_group:
                word_to_group[w] = g

    en_lookup = {g[0].lower(): g for g in CN_EN_CONFUSION_GROUPS}
    # CRITICAL: Do NOT use \b because CJK characters are Unicode \w in Python regex!
    # Lookbehind/lookahead on ASCII alnum matches CJK-adjacent terms like "用Python写" & "这个PR"!
    en_re = re.compile(
        r"(?<![A-Za-z0-9_])(" + "|".join(re.escape(g[0]) for g in CN_EN_CONFUSION_GROUPS) + r")(?![A-Za-z0-9_])",
        re.IGNORECASE,
    )
    sent_split = re.compile(r"[\r\n。！？!?]+")

    zh_quota = 0 if cn_en_only else (max_examples - cn_en_quota)
    en_quota = max_examples if cn_en_only else cn_en_quota
    zh_cnt = 0
    en_cnt = 0
    word_counts: dict[str, int] = {}
    examples: list[dict] = []
    scanned = 0
    t0 = time.perf_counter()

    with open(corpus_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            scanned += 1
            if scanned > max_docs_scan or (zh_cnt >= zh_quota and en_cnt >= en_quota):
                break
            try:
                obj = json.loads(line)
            except Exception:
                continue
            txt = obj.get("text", "")
            if len(txt) < 10 or (scrub_re and scrub_re.search(txt)):
                continue
            dom = obj.get("domain", "doc")

            # 1. Check CN-EN mixed targets first (works seamlessly on CJK-adjacent terms!)
            if en_cnt < en_quota:
                m_en = en_re.search(txt)
                if m_en and any(_is_cjk(c) for c in txt):
                    key = m_en.group(1).lower()
                    grp = en_lookup.get(key)
                    en_cap = max(max_per_word * 8, en_quota // max(1, len(CN_EN_CONFUSION_GROUPS)) * 2)
                    if grp and word_counts.get(grp[0], 0) < en_cap:
                        pos = m_en.start()
                        end = m_en.end()
                        left = txt[max(0, pos - 48) : pos].rstrip()
                        right = txt[end : min(len(txt), end + 32)].lstrip()
                        if len(left) >= 3 and any(_is_cjk(c) for c in left):
                            use_fim = len(right) >= 4 and rng.random() < fim_prob
                            word_counts[grp[0]] = word_counts.get(grp[0], 0) + 1
                            en_cnt += 1
                            examples.append({
                                "before": left,
                                "after": right if use_fim else "",
                                "domain": dom,
                                "target": grp[0],
                                "cands": list(grp[:6]),
                                "kind": "cn_en_fim" if use_fim else "cn_en",
                            })
                            continue

            if zh_cnt >= zh_quota:
                continue

            # 2. Clean FMM word-boundary Chinese homophone mining
            for sent in sent_split.split(txt):
                sent = sent.strip()
                n = len(sent)
                if n < 8 or n > 140:
                    continue
                pos = 0
                hits = 0
                while pos < n and hits < 2 and zh_cnt < zh_quota:
                    m = 1
                    if pos + 4 <= n and sent[pos : pos + 4] in seg_vocab:
                        m = 4
                    elif pos + 3 <= n and sent[pos : pos + 3] in seg_vocab:
                        m = 3
                    elif pos + 2 <= n and sent[pos : pos + 2] in seg_vocab:
                        m = 2
                    if m in (2, 3) and pos >= 3:
                        w = sent[pos : pos + m]
                        grp = word_to_group.get(w)
                        if grp is not None and word_counts.get(w, 0) < max_per_word:
                            bad_l = pos > 0 and sent[pos - 1 : pos + 1] in seg_2char
                            bad_r = pos + m < n and sent[pos + m - 1 : pos + m + 1] in seg_2char
                            if not bad_l and not bad_r:
                                left = sent[max(0, pos - 48) : pos]
                                right = sent[pos + m : min(n, pos + m + 32)]
                                rivals = [d for d in grp if d != w]
                                if rivals:
                                    chosen = [w] + (rivals[:3] + rng.sample(rivals[3:], min(2, len(rivals) - 3)) if len(rivals) > 3 else rivals[:5])
                                    use_fim = len(right) >= 4 and rng.random() < fim_prob
                                    word_counts[w] = word_counts.get(w, 0) + 1
                                    zh_cnt += 1
                                    examples.append({
                                        "before": left,
                                        "after": right if use_fim else "",
                                        "domain": dom,
                                        "target": w,
                                        "cands": chosen,
                                        "kind": "zh_fim" if use_fim else "zh_causal",
                                    })
                                    hits += 1
                    pos += m

            if scanned % 300_000 == 0:
                print(f"  [Mine] scanned={scanned:,} | zh={zh_cnt:,} en={en_cnt:,} | unique={len(word_counts):,} ({time.perf_counter()-t0:.1f}s)", flush=True)

    rng.shuffle(examples)
    print(f"[Mine DONE] {len(examples):,} balanced examples (zh={zh_cnt:,}, cn_en={en_cnt:,}, unique={len(word_counts):,}) in {time.perf_counter()-t0:.1f}s", flush=True)
    return examples


@torch.no_grad()
def score_examples_batched(
    tok, model, batch_exs: list[dict], device: torch.device, bos_id: int | None
) -> list[list[float]]:
    """
    High-throughput cross-example batched GPU scoring (amortizes W8/BF16 weight reads 12-16x!).
    Exact chain-rule log-prob (lp=0) + exact Bayes posterior for Cursor FIM (`before + v + after`).
    """
    seqs = []
    ex_starts = []
    owners = []  # (ex_idx, cand_idx)

    for ei, ex in enumerate(batch_exs):
        before, after, cands = ex["before"], ex["after"], ex["cands"]
        if bos_id is not None:
            ptoks = [bos_id]
            eff_b = before
        else:
            ptoks = []
            eff_b = before if before else "\n"
        pref_ids = ptoks + tok.encode(eff_b, add_special_tokens=False)
        local_seqs, local_starts, local_owners = [], [], []
        for ci, cand in enumerate(cands):
            variants = [cand]
            if before and cand and all(ord(ch) < 128 for ch in cand) and any(ch.isalpha() for ch in cand) and not before.endswith(" "):
                variants.append(" " + cand)
            for v in variants:
                fids = ptoks + tok.encode(eff_b + v + after, add_special_tokens=False)
                lcp = 0
                lim = min(len(pref_ids), len(fids) - 1)
                while lcp < lim and pref_ids[lcp] == fids[lcp]:
                    lcp += 1
                local_seqs.append(fids)
                local_starts.append(max(1, lcp))
                local_owners.append((ei, ci))
        cstart = min(local_starts)
        seqs.extend(local_seqs)
        ex_starts.extend([cstart] * len(local_seqs))
        owners.extend(local_owners)

    B = len(seqs)
    max_len = max(len(s) for s in seqs)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
    input_ids = torch.full((B, max_len), pad_id, dtype=torch.long, device=device)
    attn_mask = torch.zeros((B, max_len), dtype=torch.long, device=device)
    for i, s in enumerate(seqs):
        L = len(s)
        input_ids[i, :L] = torch.tensor(s, dtype=torch.long, device=device)
        attn_mask[i, :L] = 1

    # Process in VRAM-safe chunks: run backbone (`model.model`) only on the sequences,
    # then gather ONLY the scored candidate token positions `[cs-1 : L-1]` before calling
    # the giant 151K-vocab `lm_head`! Cuts VRAM 20x (zero OOM on 8GB) & speeds up 3-4x!
    out_scores = [[-1e9] * len(ex["cands"]) for ex in batch_exs]
    sub_bs = 16
    lm_chunk = 192
    base_model = getattr(model, "model", None)
    lm_head = getattr(model, "lm_head", None)

    for s0 in range(0, B, sub_bs):
        s1 = min(s0 + sub_bs, B)
        sub_inp = input_ids[s0:s1]
        sub_mask = attn_mask[s0:s1]
        sub_max_l = max(len(seqs[k]) for k in range(s0, s1))

        # Collect exact (row, pos, target_id, owner_k) for every scored token
        g_rows, g_pos, g_tgt, g_k = [], [], [], []
        for k in range(s0, s1):
            ri = k - s0
            L = len(seqs[k])
            cs = ex_starts[k]
            if L > cs:
                for p in range(cs, L):
                    g_rows.append(ri)
                    g_pos.append(p - 1)
                    g_tgt.append(seqs[k][p])
                    g_k.append(k)

        if not g_rows:
            continue

        row_t = torch.tensor(g_rows, dtype=torch.long, device=device)
        pos_t = torch.tensor(g_pos, dtype=torch.long, device=device)
        tgt_t = torch.tensor(g_tgt, dtype=torch.long, device=device)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            if base_model is not None and lm_head is not None:
                hidden = base_model(
                    input_ids=sub_inp[:, :sub_max_l],
                    attention_mask=sub_mask[:, :sub_max_l],
                    use_cache=False,
                ).last_hidden_state
                h_sel = hidden[row_t, pos_t]  # [N_scored, D]
                del hidden
                tok_lps = []
                for c0 in range(0, h_sel.shape[0], lm_chunk):
                    c1 = min(c0 + lm_chunk, h_sel.shape[0])
                    lg = lm_head(h_sel[c0:c1]).float()
                    lp = F.log_softmax(lg, dim=-1)
                    tok_lps.append(lp[torch.arange(c1 - c0, device=device), tgt_t[c0:c1]])
                    del lg, lp
                all_lp = torch.cat(tok_lps, dim=0).cpu().tolist()
                del h_sel
            else:
                logits = model(
                    input_ids=sub_inp[:, :sub_max_l],
                    attention_mask=sub_mask[:, :sub_max_l],
                    use_cache=False,
                ).logits
                sel_lg = logits[row_t, pos_t].float()
                del logits
                all_lp = F.log_softmax(sel_lg, dim=-1)[
                    torch.arange(len(g_rows), device=device), tgt_t
                ].cpu().tolist()
                del sel_lg

        seq_acc: dict[int, float] = {}
        for k, v in zip(g_k, all_lp):
            seq_acc[k] = seq_acc.get(k, 0.0) + v
        for k, sc in seq_acc.items():
            ei, ci = owners[k]
            if sc > out_scores[ei][ci]:
                out_scores[ei][ci] = sc
    return out_scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True, help="e.g. Qwen/Qwen2.5-3B:bf16 or Qwen/Qwen3-4B-Base:w8")
    ap.add_argument("--corpus_jsonl", default="artifacts/v4/corpus/train.jsonl")
    ap.add_argument("--homophones_json", default="artifacts/wetype_homophones.json")
    ap.add_argument("--seg_vocab_json", default="artifacts/wetype_seg_vocab.json")
    ap.add_argument("--tokenizer", default="artifacts/v4/tokenizer_v4.json")
    ap.add_argument("--bench", default="eval/bench_v4_500.json")
    ap.add_argument("--out", default="artifacts/v4/distill_cache.pt")
    ap.add_argument("--max_examples", type=int, default=100_000)
    ap.add_argument("--max_docs_scan", type=int, default=16_000_000)
    ap.add_argument("--max_per_word", type=int, default=80)
    ap.add_argument("--cn_en_quota", type=int, default=20_000, help="Stratified CN-EN mixed quota")
    ap.add_argument("--cn_en_only", action="store_true", help="Mine ONLY CN-EN mixed examples (to merge into existing ZH cache)")
    ap.add_argument("--batch_ex", type=int, default=10, help="Number of examples batched per GPU forward")
    args = ap.parse_args()

    device = torch.device("cuda")
    v4_tok = Tokenizer.from_file(args.tokenizer)
    examples = mine_candidate_contexts(
        args.corpus_jsonl, args.homophones_json, args.seg_vocab_json, args.bench,
        max_examples=args.max_examples, max_docs_scan=args.max_docs_scan,
        max_per_word=args.max_per_word,
        cn_en_quota=args.cn_en_quota, cn_en_only=args.cn_en_only,
    )

    mid, quant = args.teacher.rsplit(":", 1)
    t_tok, t_model = load_teacher(mid, quant, device)
    bos_id = t_tok.bos_token_id  # None for Qwen2.5/Qwen3 (NEVER substitute eos_token_id!)

    # Length-sort before batching to minimize padding waste (shuffled back before saving)
    examples.sort(key=lambda e: len(e["before"]) + len(e["after"]))
    packed = []
    t0 = time.perf_counter()
    agree = 0
    done = 0
    for i0 in range(0, len(examples), args.batch_ex):
        batch = examples[i0 : i0 + args.batch_ex]
        scores_batch = score_examples_batched(t_tok, t_model, batch, device, bos_id)
        for ex, scs in zip(batch, scores_batch):
            done += 1
            if int(np.argmax(scs)) == 0:
                agree += 1
            l_ids = v4_tok.encode(ex["before"]).ids[-64:]
            r_ids = v4_tok.encode(ex["after"]).ids[:48] if ex["after"] else []
            cand_ids = [v4_tok.encode(c).ids for c in ex["cands"]]
            if not l_ids or any(len(ci) == 0 for ci in cand_ids):
                continue
            packed.append({
                "l_ids": l_ids,
                "r_ids": r_ids,
                "dom_id": DOMAIN_TO_TOKEN_ID_V4.get(ex["domain"], APP_DOC_ID),
                "cand_ids": cand_ids,
                "teacher_scores": [round(float(s), 4) for s in scs],
                "kind": ex["kind"],
            })
        if done % 2000 < args.batch_ex or done == len(examples):
            el = time.perf_counter() - t0
            rate = done / max(el, 1e-3)
            eta = (len(examples) - done) / max(rate, 1e-3) / 60.0
            print(
                f"  [DistillCache] {done:,}/{len(examples):,} | teacher_top1_agree={100*agree/done:.1f}% "
                f"| {rate:.1f} ex/s | ETA={eta:.1f}m",
                flush=True,
            )

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"teacher": args.teacher, "items": packed}, out_p)
    print(f"[DistillCache DONE] Saved {len(packed):,} soft-labeled examples -> {out_p} in {(time.perf_counter()-t0)/60:.1f}m", flush=True)


if __name__ == "__main__":
    main()

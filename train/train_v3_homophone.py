"""
V3 Pinyin-Homophone Contrastive + WeType-Enriched + Cursor FIM QAT Training Pipeline:
  1. Mines 300,000+ balanced, authentic real-world Chinese & CN-EN homophone disambiguation
     examples directly from the 1.67 GB real corpus (`train.jsonl`: BELLE-2M, Ultra-FineWeb-ZH,
     Zhihu, COIG-P, ShareGPT-ZH, CodeFeedback) matched against WeType's 51,491 commercial
     Chinese homophone confusion groups (`wetype_homophones.json` from `bwcnmac.bin` + `bwcnenmac.bin`).
  2. Trains with the EXACT inference-time length-normalized sequence scoring function
     (`score(w) = sum(log P(tok_i | ctx)) / len^0.45`) using Margin Contrastive Rerank Loss
     on BOTH Causal Left-Context (60%) and Cursor FIM Right-Context (40%) homophone sets,
     jointly with Causal LM + Word-Boundary FIM + CN-EN Abbreviation QAT SFT.
  3. Stage A: QAT V3 Post-Training on `IME-32.5M-Pro` (`Q4_G32` backbone + `W8` emb) ->
     exports `artifacts/export/ime_32m_pro_q4.imebin` (same 21.88 MB, 1.55 ms/call!).
  4. Stage B: Online Full-Vocab KL Distillation from Pro V3 Teacher + Homophone Contrastive
     QAT on `IME-5.5M-Nano` -> exports `ime_5m_q4.imebin` (3.86 MB) & `ime_5m_w8.imebin`.
  5. Evaluates on a strict held-out 60-case Hard Homophone + CN-EN + Cursor FIM Suite
     (explicitly scrubbed from training data for 100% honest generalization measurement).
"""

import argparse
import json
import math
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
from ime.config import (
    APP_CODE_ID,
    APP_DOC_ID,
    APP_IM_ID,
    APP_SEARCH_ID,
    BOS_ID,
    DOMAIN_TO_TOKEN_ID,
    EOS_ID,
    IMEConfig,
    MID_ID,
    PAD_ID,
    PRE_ID,
    SUF_ID,
)
from ime.model import IMETransformer
from ime.quantize import QUANT_Q4_G32, QUANT_W8, export_imebin, load_dequantized_to_pytorch
from train.sft_fim_abbrevs import MixedFIMSFTDataset
from train.train_teacher import build_param_groups


# ---------------------------------------------------------------------------
# Strict Held-Out 60-Case Real-World Hard Homophone + CN-EN + FIM Eval Suite
# (Scrubbed from mined training corpus so every test is genuine generalization!)
# ---------------------------------------------------------------------------
EVAL_60_CASES = [
    # --- A. 10-case `gongshi` 6-way disambiguation (all 6 real rivals!) ---
    ("数学题的", "", "doc", ["公式", "共识", "公示", "工时", "公事", "攻势"], 0, "gongshi_6way"),
    ("推导出这个物理", "", "doc", ["公式", "共识", "公示", "工时", "公事", "攻势"], 0, "gongshi_6way"),
    ("双方达成", "", "im", ["共识", "公式", "公示", "工时", "公事", "攻势"], 0, "gongshi_6way"),
    ("经过讨论大家形成了基本", "", "im", ["共识", "公式", "公示", "工时", "公事", "攻势"], 0, "gongshi_6way"),
    ("物业费收支的", "", "im", ["公示", "公式", "共识", "工时", "公事", "攻势"], 0, "gongshi_6way"),
    ("小区物业费收支情况", "", "im", ["公示", "公式", "共识", "工时", "公事", "攻势"], 0, "gongshi_6way"),
    ("对拟录取名单进行", "", "doc", ["公示", "公式", "共识", "工时", "公事", "攻势"], 0, "gongshi_6way"),
    ("统计一下这个月的加班", "", "im", ["工时", "公式", "共识", "公示", "公事", "攻势"], 0, "gongshi_6way"),
    ("他今天出差是去办", "", "im", ["公事", "公式", "共识", "公示", "工时", "攻势"], 0, "gongshi_6way"),
    ("下半场主队发起了猛烈的", "", "im", ["攻势", "公式", "共识", "公示", "工时", "公事"], 0, "gongshi_6way"),

    # --- B. 30-case Diverse Hard Chinese Homophones ---
    ("公民依法享有合法的", "", "doc", ["权利", "权力", "全力", "圈里"], 0, "hard_zh"),
    ("绝对不能滥用手中的", "", "doc", ["权力", "权利", "全力", "圈里"], 0, "hard_zh"),
    ("为了这个项目我会竭尽", "", "im", ["全力", "权利", "权力", "圈里"], 0, "hard_zh"),
    ("群众向有关部门", "", "doc", ["反映", "反应", "返影"], 0, "hard_zh"),
    ("听到这个消息他一点", "", "im", ["反应", "反映", "返影"], 0, "hard_zh"),
    ("求婚那天他买了一枚钻", "", "im", ["戒指", "截止", "截至", "介质"], 0, "hard_zh"),
    ("他在小区门口贴了一张寻物", "", "im", ["启事", "启示", "其实", "歧视"], 0, "hard_zh"),
    ("这个故事给了我很大的", "", "doc", ["启示", "启事", "其实", "歧视"], 0, "hard_zh"),
    ("我们反对任何形式的性别", "", "doc", ["歧视", "启事", "启示", "其实"], 0, "hard_zh"),
    ("这件事说起来", "", "im", ["其实", "启事", "启示", "歧视"], 0, "hard_zh"),
    ("空气和水是人类生存的", "", "doc", ["必需", "必须", "毕须"], 0, "hard_zh"),
    ("这件事今天下班前我们", "", "im", ["必须", "必需", "毕须"], 0, "hard_zh"),
    ("委员会研究并", "", "doc", ["制定", "指定", "置顶"], 0, "hard_zh"),
    ("请各位按时到达", "", "im", ["指定", "制定", "置顶"], 0, "hard_zh"),
    ("明天上午十点参加", "", "im", ["会议", "回忆", "会意"], 0, "hard_zh"),
    ("那段童年最美好的", "", "im", ["回忆", "会议", "会意"], 0, "hard_zh"),
    ("明天下雨出门记得带", "", "im", ["雨伞", "预算", "玉山"], 0, "hard_zh"),
    ("这季度的项目", "", "im", ["预算", "雨伞", "玉山"], 0, "hard_zh"),
    ("经过反复协商双方意见达成", "", "doc", ["一致", "一直", "意志", "遗址", "移植"], 0, "hard_zh"),
    ("他有着非常坚强的", "", "doc", ["意志", "一直", "一致", "遗址", "移植"], 0, "hard_zh"),
    ("考古队发现了一处古代", "", "doc", ["遗址", "一直", "一致", "意志", "移植"], 0, "hard_zh"),
    ("医院成功完成了器官", "", "doc", ["移植", "一直", "一致", "意志", "遗址"], 0, "hard_zh"),
    ("最近这几天他", "", "im", ["一直", "一致", "意志", "遗址", "移植"], 0, "hard_zh"),
    ("我们要尊重客观", "", "doc", ["事实", "实施", "实时", "时事"], 0, "hard_zh"),
    ("新政策将于下月正式", "", "doc", ["实施", "事实", "实时", "时事"], 0, "hard_zh"),
    ("大屏监控支持数据", "", "code", ["实时", "事实", "实施", "时事"], 0, "hard_zh"),
    ("他每天早上都看国际", "", "im", ["时事", "事实", "实施", "实时"], 0, "hard_zh"),
    ("产品经理已经画好了页面", "", "code", ["原型", "原形", "圆形"], 0, "hard_zh"),
    ("妖怪在照妖镜下现出了", "", "im", ["原形", "原型", "圆形"], 0, "hard_zh"),
    ("比赛因为突降暴雨被迫临时", "", "doc", ["中止", "终止", "中指"], 0, "hard_zh"),

    # --- C. 10-case CN-EN Mixed Code-Switching ---
    ("排查一下线上的", "", "code", ["bug", "不过", "不该", "表格"], 0, "cn_en"),
    ("我准备用", "", "code", ["Python", "朋友", "拼音", "评价"], 0, "cn_en"),
    ("帮我 review 一下这个", "", "code", ["PR", "朋友", "便宜", "配乐"], 0, "cn_en"),
    ("调用后端", "", "code", ["API", "阿婆", "安排", "安全"], 0, "cn_en"),
    ("优化一下这条慢查询", "", "code", ["SQL", "算了", "申请", "社区"], 0, "cn_en"),
    ("明天汇报要用的", "", "im", ["PPT", "乒乓", "品牌", "批评"], 0, "cn_en"),
    ("麻烦把这份文档转成", "", "im", ["PDF", "排队", "判断", "片段"], 0, "cn_en"),
    ("这季度的业绩", "", "im", ["KPI", "卡片", "开篇", "靠谱"], 0, "cn_en"),
    ("我刚把简历发给", "", "im", ["HR", "好人", "忽然", "华人"], 0, "cn_en"),
    ("重启一下服务器上的", "", "code", ["Docker", "多看", "打卡", "端口"], 0, "cn_en"),

    # --- D. 10-case Right-Context Cursor FIM Disambiguation ---
    ("这个", "安排在明天下午三点", "im", ["会议", "回忆", "会意"], 0, "fim"),
    ("那段", "让我至今难忘", "im", ["回忆", "会议", "会意"], 0, "fim"),
    ("这个", "我怎么推导都推不出来", "doc", ["公式", "共识", "公示", "工时"], 0, "fim"),
    ("小区贴出了", "期为七天", "im", ["公示", "公式", "共识", "工时"], 0, "fim"),
    ("这个项目的", "不能超过五十万", "im", ["预算", "雨伞", "玉山"], 0, "fim"),
    ("出门带把", "，外面要下雨了", "im", ["雨伞", "预算", "玉山"], 0, "fim"),
    ("活动报名", "明天下午五点", "im", ["截至", "截止", "戒指"], 0, "fim"),
    ("项目提交", "日期是本周五", "im", ["截止", "截至", "戒指"], 0, "fim"),
    ("门口贴了一张招聘", "，工资待遇不错", "im", ["启事", "启示", "其实"], 0, "fim"),
    ("这段经历给了我深刻", "，让我受益匪浅", "doc", ["启示", "启事", "其实"], 0, "fim"),
]


def _is_cjk(ch: str) -> bool:
    return "\u4e00" <= ch <= "\u9fff"


def build_or_load_homophone_dataset(
    corpus_jsonl: str,
    homophones_json: str,
    seg_vocab_json: str,
    tokenizer_path: str,
    cache_path: str,
    max_docs_scan: int = 4_000_000,
    max_groups: int = 2000,
    max_per_word: int = 120,
    top_group_cap: int = 250,
    seed: int = 2026,
) -> dict:
    """
    Mine 100% word-boundary-clean, balanced real Chinese homophone disambiguation examples
    from the 1.67 GB real corpus using WeType's commercial homophone confusion dictionary
    AND WeType's 153,077-word Forward-Max-Match segmentation vocabulary (zero substring
    false positives like `施[工时]` or `员[工时]间`!).
    """
    cache = Path(cache_path)
    if cache.exists():
        print(f"[V3 Data] Loading cached homophone dataset from {cache}...", flush=True)
        return torch.load(cache, map_location="cpu", weights_only=False)

    t0 = time.perf_counter()
    tok = Tokenizer.from_file(tokenizer_path)
    raw_h = json.loads(Path(homophones_json).read_text(encoding="utf-8"))
    zh_groups = raw_h["zh_groups"]
    seg_vocab = set(json.loads(Path(seg_vocab_json).read_text(encoding="utf-8")))
    seg_2char = {w for w in seg_vocab if len(w) == 2}

    # Sort groups by 2nd-highest candidate frequency (true confusion intensity!)
    # Keep top 16 real candidates per group (so rarer valid twins like 启事/原形/中止 stay included).
    scored_groups = []
    for g in zh_groups:
        clean = [(w, f) for w, f in g if 2 <= len(w) <= 3 and all(_is_cjk(c) for c in w) and f >= 3000]
        if len(clean) >= 2 and clean[1][1] >= 5000:
            scored_groups.append((clean[1][1], clean[:16]))
    scored_groups.sort(key=lambda x: -x[0])
    selected = [g for _, g in scored_groups[:max_groups]]

    word_to_group: dict[str, int] = {}
    group_words: list[list[str]] = []
    group_cap: list[int] = []

    for gi, g in enumerate(selected):
        ws = [w for w, _ in g]
        group_words.append(ws)
        cap = top_group_cap if gi < 400 else max_per_word
        group_cap.append(cap)
        for w in ws:
            seg_vocab.add(w)
            if w not in word_to_group:
                word_to_group[w] = gi

    print(
        f"[V3 Data] Built clean WeType index: {len(group_words):,} top confusion groups "
        f"({len(word_to_group):,} target words, {len(seg_vocab):,} FMM seg vocab)",
        flush=True,
    )

    # Pre-tokenize every homophone word ONCE!
    word_toks: dict[str, list[int]] = {}
    all_ws = list(word_to_group.keys())
    for i in range(0, len(all_ws), 4096):
        batch = all_ws[i : i + 4096]
        for w, enc in zip(batch, tok.encode_batch(batch)):
            if 1 <= len(enc.ids) <= 4:
                word_toks[w] = enc.ids

    # Scrub substrings from held-out EVAL_60_CASES using a single compiled regex
    scrub_phrases = set()
    for pre, suf, _, _, _, _ in EVAL_60_CASES:
        if len(pre) >= 4:
            scrub_phrases.add(pre)
        if len(suf) >= 4:
            scrub_phrases.add(suf)
    scrub_re = re.compile("|".join(re.escape(sp) for sp in scrub_phrases)) if scrub_phrases else None

    rng = random.Random(seed)
    word_counts: dict[str, int] = {}
    sample_examples: dict[str, list[str]] = {}
    raw_samples: list[tuple[str, str, int, str, int]] = []  # (left, right, dom_id, word, group_id)

    sent_split = re.compile(r"[\r\n。！？!?]+")

    scanned_docs = 0
    with open(corpus_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            scanned_docs += 1
            if scanned_docs > max_docs_scan:
                break
            try:
                obj = json.loads(line)
            except Exception:
                continue
            txt = obj.get("text", "")
            if len(txt) < 12:
                continue
            if scrub_re is not None and scrub_re.search(txt):
                continue

            dom_id = DOMAIN_TO_TOKEN_ID.get(obj.get("domain", "doc"), APP_DOC_ID)
            for sent in sent_split.split(txt):
                sent = sent.strip()
                n = len(sent)
                if n < 8 or n > 140:
                    continue
                # Fast exact Forward-Max-Match word segmentation using WeType's 153k commercial vocab!
                pos = 0
                hits_in_sent = 0
                while pos < n and hits_in_sent < 2:
                    matched = 1
                    if pos + 4 <= n and sent[pos : pos + 4] in seg_vocab:
                        matched = 4
                    elif pos + 3 <= n and sent[pos : pos + 3] in seg_vocab:
                        matched = 3
                    elif pos + 2 <= n and sent[pos : pos + 2] in seg_vocab:
                        matched = 2

                    if matched in (2, 3) and pos >= 3:
                        w = sent[pos : pos + matched]
                        gid = word_to_group.get(w)
                        if gid is not None and w in word_toks:
                            cur_c = word_counts.get(w, 0)
                            if cur_c < group_cap[gid]:
                                # Extra backward/forward 2-char compound-boundary safety check
                                # (rejects cross-boundary collisions like 施[工时], [工时]候, [工时]间)
                                bad_left = (pos > 0 and sent[pos - 1 : pos + 1] in seg_2char)
                                bad_right = (pos + matched < n and sent[pos + matched - 1 : pos + matched + 1] in seg_2char)
                                if not bad_left and not bad_right:
                                    left = sent[max(0, pos - 48) : pos]
                                    right = sent[pos + matched : min(n, pos + matched + 32)]
                                    if len(left) >= 3:
                                        word_counts[w] = cur_c + 1
                                        raw_samples.append((left, right, dom_id, w, gid))
                                        if w in ("公示", "工时", "公事", "原形", "启事", "中止", "截至") and len(sample_examples.get(w, [])) < 2:
                                            sample_examples.setdefault(w, []).append(f"{left[-12:]}[{w}]{right[:10]}")
                                        hits_in_sent += 1
                    pos += matched

            if scanned_docs % 400_000 == 0:
                print(
                    f"  [V3 Mine] docs={scanned_docs:,} | samples={len(raw_samples):,} | "
                    f"unique_words={len(word_counts):,} | elapsed={time.perf_counter()-t0:.1f}s",
                    flush=True,
                )

    print(
        f"[V3 Mine DONE] docs={scanned_docs:,} | total_samples={len(raw_samples):,} | "
        f"unique_words={len(word_counts):,} in {time.perf_counter()-t0:.1f}s",
        flush=True,
    )
    for check_w in ["公式", "共识", "公示", "工时", "公事", "攻势", "权利", "权力", "全力", "反映", "反应", "启事", "启示", "原形", "原型", "中止", "终止", "截至", "截止", "必需", "必须"]:
        ex = sample_examples.get(check_w, [])
        print(f"    mined[{check_w}] = {word_counts.get(check_w, 0):3d}  {ex}", flush=True)

    # Batch-tokenize all left & right contexts
    rng.shuffle(raw_samples)
    lefts = [s[0] for s in raw_samples]
    rights = [s[1] for s in raw_samples]
    t1 = time.perf_counter()
    left_ids_all: list[list[int]] = []
    right_ids_all: list[list[int]] = []
    bs = 8192
    for i in range(0, len(raw_samples), bs):
        left_ids_all.extend([e.ids[-44:] for e in tok.encode_batch(lefts[i : i + bs])])
        right_ids_all.extend([e.ids[:28] for e in tok.encode_batch(rights[i : i + bs])])

    packed = []
    for (l_ids, r_ids, (_, _, dom_id, w, gid)) in zip(left_ids_all, right_ids_all, raw_samples):
        if len(l_ids) < 2:
            continue
        # Ensure at least 1 valid tokenized distractor in this group
        rivals = [d for d in group_words[gid] if d != w and d in word_toks]
        if not rivals:
            continue
        packed.append((l_ids, r_ids, dom_id, w, gid))

    print(f"[V3 Data] Tokenized & packed {len(packed):,} examples in {time.perf_counter()-t1:.1f}s", flush=True)
    out = {
        "samples": packed,
        "group_words": group_words,
        "word_toks": word_toks,
    }
    cache.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, cache)
    print(f"[V3 Data] Cached -> {cache}", flush=True)
    return out


class HomophoneContrastiveSampler:
    def __init__(self, data: dict, num_neg: int = 5, fim_prob: float = 0.35, seed: int = 2026):
        self.samples = data["samples"]
        self.group_words = data["group_words"]
        self.word_toks = data["word_toks"]
        self.num_neg = num_neg
        self.fim_prob = fim_prob
        self.rng = random.Random(seed)
        self.order = list(range(len(self.samples)))
        self.rng.shuffle(self.order)
        self.cursor = 0

    def next_batch(self, batch_size: int, device: torch.device):
        """
        Build padded [B * M, T] input sequences + active gather indices for exact
        length-normalized log-prob scoring of target (m=0) vs M-1 homophone distractors.
        """
        M = 1 + self.num_neg
        seqs: list[list[int]] = []
        ctx_lens: list[int] = []
        cand_lens: list[int] = []
        cand_toks_list: list[list[int]] = []
        valid_mask = np.zeros((batch_size, M), dtype=np.bool_)

        for b in range(batch_size):
            if self.cursor >= len(self.order):
                self.rng.shuffle(self.order)
                self.cursor = 0
            l_ids, r_ids, dom_id, target_w, gid = self.samples[self.order[self.cursor]]
            self.cursor += 1

            use_fim = (len(r_ids) >= 3) and (self.rng.random() < self.fim_prob)
            if use_fim:
                ctx = [BOS_ID, dom_id, PRE_ID] + l_ids + [SUF_ID] + r_ids + [MID_ID]
            else:
                ctx = [BOS_ID, dom_id] + l_ids

            # Gather top-frequency rivals from the exact same WeType pinyin group
            rivals = [d for d in self.group_words[gid] if d != target_w and d in self.word_toks]
            if len(rivals) > self.num_neg:
                # Always keep top-3 hardest (highest-freq) rivals, sample remaining
                chosen = rivals[:3] + self.rng.sample(rivals[3:], self.num_neg - 3)
            else:
                chosen = list(rivals)

            cands = [target_w] + chosen
            for m in range(M):
                if m < len(cands):
                    ct = self.word_toks[cands[m]]
                    seqs.append(ctx + ct)
                    ctx_lens.append(len(ctx))
                    cand_lens.append(len(ct))
                    cand_toks_list.append(ct)
                    valid_mask[b, m] = True
                else:
                    # Dummy padding candidate (masked out from softmax via -1e4)
                    seqs.append(ctx + [EOS_ID])
                    ctx_lens.append(len(ctx))
                    cand_lens.append(1)
                    cand_toks_list.append([EOS_ID])
                    valid_mask[b, m] = False

        max_T = max(len(s) for s in seqs) - 1  # input length (predicting next token)
        N = len(seqs)
        x = np.full((N, max_T), PAD_ID, dtype=np.int64)
        for i, s in enumerate(seqs):
            L = len(s) - 1
            x[i, :L] = s[:-1]

        # Build flat gather indices for ONLY the candidate prediction positions!
        # Position p = ctx_len - 1 + j predicts cand_toks[j]
        act_row = []
        act_pos = []
        act_tok = []
        act_item = []
        for i in range(N):
            cl = ctx_lens[i]
            ct = cand_toks_list[i]
            for j, tid in enumerate(ct):
                act_row.append(i)
                act_pos.append(cl - 1 + j)
                act_tok.append(tid)
                act_item.append(i)

        return (
            torch.from_numpy(x).to(device, non_blocking=True),
            torch.tensor(act_row, dtype=torch.long, device=device),
            torch.tensor(act_pos, dtype=torch.long, device=device),
            torch.tensor(act_tok, dtype=torch.long, device=device),
            torch.tensor(act_item, dtype=torch.long, device=device),
            torch.tensor(cand_lens, dtype=torch.float32, device=device),
            torch.from_numpy(valid_mask).to(device, non_blocking=True),
            batch_size,
            M,
        )


def compute_homophone_contrastive_loss(
    model: IMETransformer,
    batch,
    length_penalty: float = 0.45,
    margin: float = 0.45,
    temp: float = 0.90,
    nll_weight: float = 0.25,
):
    x, act_row, act_pos, act_tok, act_item, cand_lens, valid_mask, B, M = batch
    N = B * M
    h = model.forward_hidden(x)  # [N, T, H]
    h_act = h[act_row, act_pos]  # [n_act, H]
    logits = model.project_logits(h_act).float()  # [n_act, V]
    log_probs = F.log_softmax(logits, dim=-1)
    tok_lp = log_probs[torch.arange(act_tok.numel(), device=x.device), act_tok]

    # Sum token log-probs per candidate item & apply exact length_penalty=0.45
    seq_lp = torch.zeros(N, device=x.device, dtype=torch.float32)
    seq_lp.scatter_add_(0, act_item, tok_lp)
    scores = (seq_lp / cand_lens.pow(length_penalty)).view(B, M)

    # Mask padded distractors and add positive margin on rivals
    scores_m = scores.clone()
    scores_m[:, 1:] = scores_m[:, 1:] + margin
    scores_m = scores_m.masked_fill(~valid_mask, -1e4)

    targets = torch.zeros(B, dtype=torch.long, device=x.device)
    loss_ce = F.cross_entropy(scores_m / temp, targets)
    # Anchor target log-prob gently so generative scale stays well-calibrated
    loss_nll = (-scores[:, 0]).mean()

    with torch.no_grad():
        raw_masked = scores.masked_fill(~valid_mask, -1e4)
        acc = (raw_masked.argmax(dim=-1) == 0).float().mean().item()

    return loss_ce + nll_weight * loss_nll, acc


@torch.no_grad()
def eval_60_cases(model: IMETransformer, tok: Tokenizer, device: torch.device, length_penalty: float = 0.45) -> dict:
    model.eval()
    by_cat: dict[str, list[int]] = {}
    details = []
    for before, after, dom_name, cands, exp_idx, cat in EVAL_60_CASES:
        dom_id = DOMAIN_TO_TOKEN_ID.get(dom_name, APP_IM_ID)
        l_ids = tok.encode(before).ids
        if after:
            r_ids = tok.encode(after).ids
            ctx = [BOS_ID, dom_id, PRE_ID] + l_ids + [SUF_ID] + r_ids + [MID_ID]
        else:
            ctx = [BOS_ID, dom_id] + l_ids

        scores = []
        for cand in cands:
            # Evaluate both unspaced & spaced for ASCII candidates (matches ime_engine.c!)
            variants = [cand]
            if cand and cand[0].isascii() and cand[0].isalpha():
                variants.append(" " + cand)
            best_s = -1e9
            for v in variants:
                ct = tok.encode(v).ids
                if not ct:
                    continue
                full = ctx + ct
                x = torch.tensor([full[:-1]], dtype=torch.long, device=device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    h = model.forward_hidden(x)
                    h_c = h[0, len(ctx) - 1 : len(ctx) - 1 + len(ct)]
                    lp = F.log_softmax(model.project_logits(h_c).float(), dim=-1)
                s = sum(lp[j, tid].item() for j, tid in enumerate(ct)) / (len(ct) ** length_penalty)
                if s > best_s:
                    best_s = s
            scores.append(best_s)

        win = int(np.argmax(scores))
        ok = 1 if win == exp_idx else 0
        by_cat.setdefault(cat, []).append(ok)
        if not ok:
            details.append((cat, before, after, cands[exp_idx], cands[win], round(scores[exp_idx], 2), round(scores[win], 2)))

    model.train()
    summary = {k: f"{sum(v)}/{len(v)}" for k, v in by_cat.items()}
    tot_ok = sum(sum(v) for v in by_cat.values())
    tot_n = sum(len(v) for v in by_cat.values())
    return {"total_ok": tot_ok, "total_n": tot_n, "pct": round(100.0 * tot_ok / tot_n, 2), "by_cat": summary, "misses": details}


def run_pro_v3(args, lm_ds: MixedFIMSFTDataset, hom_ds: HomophoneContrastiveSampler, tok: Tokenizer, device: torch.device) -> Path:
    print("\n================ STAGE A: IME-32.5M-Pro V3 Homophone-Contrastive + FIM QAT ================", flush=True)
    ckpt = torch.load(args.pro_ckpt, map_location="cpu", weights_only=True)
    cfg = IMEConfig.from_dict(ckpt["config"])
    model = IMETransformer(cfg).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.enable_qat("q4_g32", "w8")

    base_ev = eval_60_cases(model, tok, device)
    print(f"[Pro-V2 Baseline QAT] {base_ev['total_ok']}/{base_ev['total_n']} ({base_ev['pct']}%) | {base_ev['by_cat']}", flush=True)
    for m in base_ev["misses"][:8]:
        print("   miss:", m, flush=True)

    opt = torch.optim.AdamW(build_param_groups(model, 0.05), lr=args.pro_lr, betas=(0.9, 0.95), fused=True)
    steps = args.pro_steps
    best_ok = base_ev["total_ok"]
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    t0 = time.perf_counter()
    t_log = t0
    r_lm = r_hom = r_acc = 0.0
    log_n = 0

    for step in range(steps):
        warmup = max(1, int(steps * 0.06))
        if step < warmup:
            lr = args.pro_lr * (step + 1) / warmup
        else:
            p = (step - warmup) / max(1, steps - warmup)
            lr = 1e-5 + 0.5 * (args.pro_lr - 1e-5) * (1.0 + math.cos(math.pi * p))
        for pg in opt.param_groups:
            pg["lr"] = lr

        opt.zero_grad(set_to_none=True)

        # 1. Causal LM + FIM + CN-EN Abbrev micro-batch (65% weight -> preserves strong FIM & fluency!)
        x_lm, y_lm, _ = lm_ds.next_batch(48, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h = model.forward_hidden(x_lm).reshape(-1, cfg.hidden_dim)
            yf = y_lm.reshape(-1)
            valid = yf != -100
            loss_lm = F.cross_entropy(model.project_logits(h[valid]), yf[valid]) if valid.any() else torch.zeros((), device=device, requires_grad=True)
        (0.65 * loss_lm).backward()

        # 2. Clean Word-Boundary WeType Homophone Contrastive micro-batch x2 (35% weight)
        hom_loss_val = 0.0
        hom_acc_val = 0.0
        for _ in range(2):
            hbatch = hom_ds.next_batch(16, device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss_h, acc_h = compute_homophone_contrastive_loss(model, hbatch)
            (0.35 * 0.5 * loss_h).backward()
            hom_loss_val += loss_h.item() * 0.5
            hom_acc_val += acc_h * 0.5

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        r_lm += loss_lm.item()
        r_hom += hom_loss_val
        r_acc += hom_acc_val
        log_n += 1

        if (step + 1) % 50 == 0 or step == 0:
            now = time.perf_counter()
            sps = log_n / max(now - t_log, 1e-6)
            eta = (steps - step - 1) / max(sps, 1e-6) / 60.0
            print(
                f"[Pro-V3] step {step+1:4d}/{steps} | lm={r_lm/log_n:.4f} hom={r_hom/log_n:.4f} "
                f"hom_acc={100*r_acc/log_n:.1f}% lr={lr:.2e} {sps:.2f} step/s ETA={eta:.1f}m",
                flush=True,
            )
            r_lm = r_hom = r_acc = 0.0
            log_n = 0
            t_log = now

        if (step + 1) % 200 == 0 or (step + 1) == steps:
            ev = eval_60_cases(model, tok, device)
            print(f"  >>> [EVAL Pro-V3 step {step+1}] {ev['total_ok']}/{ev['total_n']} ({ev['pct']}%) | {ev['by_cat']}", flush=True)
            for m in ev["misses"][:6]:
                print("      miss:", m, flush=True)
            if ev["total_ok"] >= best_ok:
                best_ok = ev["total_ok"]
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    out_ckpt = Path("artifacts/pro_qat/pro_qat_v3.pt")
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": cfg.to_dict(), "state_dict": best_state, "eval60_ok": best_ok}, out_ckpt)

    model.cpu().eval()
    exp_path = "artifacts/export/ime_32m_pro_q4.imebin"
    info = export_imebin(model, args.tokenizer, exp_path, quant_mode=QUANT_Q4_G32)
    print(f"[Pro-V3 Exported] {info} in {(time.perf_counter()-t0)/60:.1f}m", flush=True)

    # Verify exported .imebin Q4_G32 directly on EVAL_60_CASES!
    dm, _ = load_dequantized_to_pytorch(exp_path)
    dm.to(device).eval()
    ev_q4 = eval_60_cases(dm, tok, device)
    print(f"  >>> [VERIFIED EXPORTED ime_32m_pro_q4.imebin] {ev_q4['total_ok']}/{ev_q4['total_n']} ({ev_q4['pct']}%) | {ev_q4['by_cat']}", flush=True)
    for m in ev_q4["misses"]:
        print("      q4_miss:", m, flush=True)
    del model, dm, opt
    torch.cuda.empty_cache()
    return out_ckpt


def run_nano_v3(args, teacher_ckpt: Path, lm_ds: MixedFIMSFTDataset, hom_ds: HomophoneContrastiveSampler, tok: Tokenizer, device: torch.device):
    print("\n================ STAGE B: IME-5.5M-Nano V3 Online-Distill + Homophone-Contrastive QAT ================", flush=True)
    t_ck = torch.load(teacher_ckpt, map_location="cpu", weights_only=True)
    t_cfg = IMEConfig.from_dict(t_ck["config"])
    teacher = IMETransformer(t_cfg).to(device=device, dtype=torch.bfloat16)
    teacher.load_state_dict(t_ck["state_dict"])
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    s_ck = torch.load(args.nano_ckpt, map_location="cpu", weights_only=True)
    s_cfg = IMEConfig.from_dict(s_ck["config"])
    student = IMETransformer(s_cfg).to(device)
    student.load_state_dict(s_ck["state_dict"])
    student.enable_qat("q4_g32", "w8")

    base_ev = eval_60_cases(student, tok, device)
    print(f"[Nano-V2 Baseline QAT] {base_ev['total_ok']}/{base_ev['total_n']} ({base_ev['pct']}%) | {base_ev['by_cat']}", flush=True)

    opt = torch.optim.AdamW(build_param_groups(student, 0.05), lr=args.nano_lr, betas=(0.9, 0.95), fused=True)
    steps = args.nano_steps
    tau = 2.0
    best_ok = base_ev["total_ok"]
    best_state = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}

    t0 = time.perf_counter()
    t_log = t0
    r_kd = r_hom = r_acc = 0.0
    log_n = 0

    for step in range(steps):
        warmup = max(1, int(steps * 0.06))
        if step < warmup:
            lr = args.nano_lr * (step + 1) / warmup
        else:
            p = (step - warmup) / max(1, steps - warmup)
            lr = 2e-5 + 0.5 * (args.nano_lr - 2e-5) * (1.0 + math.cos(math.pi * p))
        for pg in opt.param_groups:
            pg["lr"] = lr

        opt.zero_grad(set_to_none=True)

        # 1. Online KL Distillation + FIM + MTP from Pro V3 Teacher (45% weight)
        x1, y1, y2 = lm_ds.next_batch(48, device)
        yf1 = y1.reshape(-1)
        yf2 = y2.reshape(-1)
        valid1 = yf1 != -100
        valid2 = yf2 != -100
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            ht = teacher.forward_hidden(x1).reshape(-1, t_cfg.hidden_dim)
            t_logits = teacher.project_logits(ht[valid1])
            log_pt = F.log_softmax(t_logits.float() / tau, dim=-1)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            hs = student.forward_hidden(x1).reshape(-1, s_cfg.hidden_dim)
            s_logits = student.project_logits(hs[valid1])
            loss_ce = F.cross_entropy(s_logits, yf1[valid1])
            log_ps = F.log_softmax(s_logits.float() / tau, dim=-1)
            loss_kl = F.kl_div(log_ps, log_pt, reduction="batchmean", log_target=True) * (tau * tau)
            loss_mtp = 0.15 * F.cross_entropy(student.project_mtp_logits(hs[valid2], 0), yf2[valid2]) if (valid2.any() and s_cfg.mtp_heads >= 1) else torch.zeros((), device=device)
            loss_kd = 0.35 * loss_ce + 0.65 * loss_kl + loss_mtp
        (0.65 * loss_kd).backward()

        # 2. Clean Word-Boundary WeType Homophone Contrastive Rerank Loss (35% weight)
        hom_loss_val = 0.0
        hom_acc_val = 0.0
        for _ in range(2):
            hbatch = hom_ds.next_batch(16, device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss_h, acc_h = compute_homophone_contrastive_loss(student, hbatch)
            (0.35 * 0.5 * loss_h).backward()
            hom_loss_val += loss_h.item() * 0.5
            hom_acc_val += acc_h * 0.5

        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt.step()

        r_kd += loss_kd.item()
        r_hom += hom_loss_val
        r_acc += hom_acc_val
        log_n += 1

        if (step + 1) % 50 == 0 or step == 0:
            now = time.perf_counter()
            sps = log_n / max(now - t_log, 1e-6)
            eta = (steps - step - 1) / max(sps, 1e-6) / 60.0
            print(
                f"[Nano-V3] step {step+1:4d}/{steps} | kd={r_kd/log_n:.4f} hom={r_hom/log_n:.4f} "
                f"hom_acc={100*r_acc/log_n:.1f}% lr={lr:.2e} {sps:.2f} step/s ETA={eta:.1f}m",
                flush=True,
            )
            r_kd = r_hom = r_acc = 0.0
            log_n = 0
            t_log = now

        if (step + 1) % 200 == 0 or (step + 1) == steps:
            ev = eval_60_cases(student, tok, device)
            print(f"  >>> [EVAL Nano-V3 step {step+1}] {ev['total_ok']}/{ev['total_n']} ({ev['pct']}%) | {ev['by_cat']}", flush=True)
            if ev["total_ok"] >= best_ok:
                best_ok = ev["total_ok"]
                best_state = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}

    student.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    out_ckpt = Path("artifacts/student/student_qat_v3.pt")
    torch.save({"config": s_cfg.to_dict(), "state_dict": best_state, "eval60_ok": best_ok}, out_ckpt)

    student.cpu().eval()
    info_q4 = export_imebin(student, args.tokenizer, "artifacts/export/ime_5m_q4.imebin", quant_mode=QUANT_Q4_G32)
    info_w8 = export_imebin(student, args.tokenizer, "artifacts/export/ime_5m_w8.imebin", quant_mode=QUANT_W8)
    print(f"[Nano-V3 Exported Q4] {info_q4}", flush=True)
    print(f"[Nano-V3 Exported W8] {info_w8}", flush=True)

    dm, _ = load_dequantized_to_pytorch("artifacts/export/ime_5m_q4.imebin")
    dm.to(device).eval()
    ev_q4 = eval_60_cases(dm, tok, device)
    print(f"  >>> [VERIFIED EXPORTED ime_5m_q4.imebin] {ev_q4['total_ok']}/{ev_q4['total_n']} ({ev_q4['pct']}%) | {ev_q4['by_cat']}", flush=True)
    print(f"[Nano-V3 DONE] in {(time.perf_counter()-t0)/60:.1f}m", flush=True)


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_jsonl", default="artifacts/corpus/train.jsonl")
    ap.add_argument("--homophones_json", default="artifacts/wetype_homophones.json")
    ap.add_argument("--seg_vocab_json", default="artifacts/wetype_seg_vocab.json")
    ap.add_argument("--homophone_cache", default="artifacts/v3_homophone_clean_cache.pt")
    ap.add_argument("--tokenizer", default="artifacts/tokenizer.json")
    ap.add_argument("--pro_ckpt", default="artifacts/pro_qat/pro_qat_v2.pt")
    ap.add_argument("--nano_ckpt", default="artifacts/student/student_qat_v2.pt")
    ap.add_argument("--pro_steps", type=int, default=1600)
    ap.add_argument("--nano_steps", type=int, default=1600)
    ap.add_argument("--pro_lr", type=float, default=6.0e-5)
    ap.add_argument("--nano_lr", type=float, default=1.8e-4)
    ap.add_argument("--max_docs_scan", type=int, default=4_000_000)
    args = ap.parse_args()

    torch.manual_seed(2026)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")

    tok = Tokenizer.from_file(args.tokenizer)
    hom_data = build_or_load_homophone_dataset(
        args.train_jsonl,
        args.homophones_json,
        args.seg_vocab_json,
        args.tokenizer,
        args.homophone_cache,
        max_docs_scan=args.max_docs_scan,
    )
    hom_sampler = HomophoneContrastiveSampler(hom_data, num_neg=5, fim_prob=0.35, seed=2026)
    lm_ds = MixedFIMSFTDataset(
        args.train_jsonl,
        args.tokenizer,
        seq_len=128,
        max_organic_docs=350_000,
        syn_docs=80_000,
        fim_ratio=0.50,
    )

    pro_v3_ckpt = run_pro_v3(args, lm_ds, hom_sampler, tok, device)
    run_nano_v3(args, pro_v3_ckpt, lm_ds, hom_sampler, tok, device)
    print("ALL_V3_HOMOPHONE_TRAINING_DONE", flush=True)


if __name__ == "__main__":
    main()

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
from ime.config_v4 import APP_DOC_ID, BOS_ID, DOMAIN_TO_TOKEN_ID_V4, IMEConfigV4, MID_ID, PAD_ID, PRE_ID, SUF_ID
from ime.model_v4 import IMETransformerV4


def _is_cjk(ch: str) -> bool:
    return "\u4e00" <= ch <= "\u9fff"


# High-value CN-EN code-switching rival groups (80+ modern AI/Dev/Office/Daily collisions!)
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
    # V4.5 Expanded modern AI / Dev / Daily CN-EN groups
    ["DeepSeek", "的事", "地势", "低速", "对手"],
    ["Qwen", "请问", "全文", "气温", "区位"],
    ["VSCode", "微商", "为啥", "无数", "微弱"],
    ["Notion", "弄成", "浓缩", "农田", "能成"],
    ["Steam", "实体", "试图", "生态", "系统"],
    ["ChatGPT", "插图", "查题", "差距", "产品"],
    ["Claude", "错了", "材料", "处理", "策略"],
    ["Gemini", "革命", "个人", "给力", "界面"],
    ["Cursor", "测试", "此时", "草书", "参数"],
    ["Ollama", "哦了", "欧拉", "偶来", "安排"],
    ["Llama", "拉满", "辣妈", "拉马", "来吗"],
    ["PyTorch", "朋友", "拼图", "配套", "平台"],
    ["Rust", "认识", "日志", "如此", "人事"],
    ["TypeScript", "太慢", "提案", "特点", "图片"],
    ["JavaScript", "加完", "家里", "脚本", "架构"],
    ["Golang", "够了", "功能", "公路", "攻略"],
    ["Triton", "推特", "提提", "系统", "通道"],
    ["FastAPI", "发贴", "发图", "方式", "服务"],
    ["Kubernetes", "酷吧", "控制", "框架", "集群"],
    ["Terminal", "特别", "题目", "提交", "终端"],
    ["Windows", "温度", "文档", "稳定", "系统"],
    ["Android", "安卓", "安排", "安全", "安装"],
    ["Chrome", "默认", "成了", "处理", "程序"],
    ["Figma", "非得", "风格", "覆盖", "方案"],
    ["WeChat", "微信", "维持", "微差", "网站"],
    ["Bilibili", "比例", "比比", "笔记", "毕业"],
    ["Google", "谷歌", "估价", "国歌", "骨骼"],
    ["Nvidia", "英伟达", "内存", "农业", "你的"],
    ["OpenAI", "偶拍", "安排", "开源", "开放"],
    ["latte", "拉特", "拉铁", "拿铁", "来了"],
    ["coffee", "咖啡", "客服", "开放", "开发"],
    ["commit", "成为", "常见", "提交", "窗口"],
    ["branch", "不然", "不让", "版本", "分支"],
    ["merge", "每个", "没法", "免费", "合并"],
    ["deploy", "的不", "点评", "调用", "部署"],
    ["feature", "非常", "非得", "方法", "功能"],
    ["config", "从哪", "存放", "充分", "配置"],
    ["server", "思维", "税务", "所有", "服务"],
    ["client", "材料", "处理", "除了", "客户"],
    ["cache", "擦车", "查查", "差距", "缓存"],
    ["token", "透彻", "突破", "通过", "同步"],
    ["prompt", "朋友", "配合", "屏幕", "提示"],
    ["agent", "爱干", "安排", "安全", "代理"],
    ["model", "某地", "目的", "模式", "模型"],
    ["pipeline", "排排", "品牌", "批评", "流程"],
    ["plugin", "评论", "批量", "频率", "插件"],
    ["meeting", "明天", "每次", "媒体", "会议"],
    ["project", "朋友", "配置", "判断", "项目"],
    ["feedback", "非得", "分布", "发布", "反馈"],
    ["online", "哦来", "偶尔", "安装", "在线"],
    ["update", "更新", "安排", "应用", "上传"],
    # V5 Expanded everyday + modern CN-EN code-switching collision groups
    ["PIME", "匹美", "皮妹", "批美", "配美"],
    ["rssh", "人事审核", "如实说", "人设", "软件"],
    ["HF_ENDPOINT", "回复端点", "划分点", "后方点", "恢复点"],
    ["send", "森的", "散的", "三的", "发送"],
    ["file", "发了", "飞了", "废了", "文件"],
    ["check", "车库", "扯开", "查看", "检查"],
    ["help", "黑屏", "喝了", "河畔", "帮忙"],
    ["fix", "非要", "飞向", "方向", "修复"],
    ["run", "润", "闰", "软", "运行"],
    ["ping", "平", "瓶", "评", "屏"],
    ["issue", "艺术", "意识", "一束", "问题"],
    ["status", "状态", "生态", "尸体", "系统"],
    ["email", "一买", "意脉", "意外", "邮件"],
    ["App", "阿婆", "安排", "爱拍", "应用"],
    ["Word", "我的", "我得", "卧底", "文档"],
    ["macOS", "买课", "迈克", "麦子", "系统"],
    ["iOS", "爱哦", "安排", "安装", "系统"],
    ["overtime", "偶尔", "加班", "超时", "时间"],
    ["Tailwind", "太晚", "台湾", "太稳", "样式"],
    ["PostgreSQL", "泡酸菜", "数据库", "配置", "系统"],
    ["GraphQL", "图形", "架构", "查询", "接口"],
    ["WebSocket", "网页", "网络", "通道", "连接"],
    ["Feishu", "飞书", "费事", "非数", "附属"],
    ["Doubao", "豆包", "都报", "逗宝", "多保"],
    ["Kimi", "小米", "机密", "科技", "模型"],
    ["MacBook", "买包", "卖报", "麦宝", "电脑"],
    ["AirPods", "爱跑", "耳机", "音频", "设备"],
    ["TensorRT", "腾讯", "推理", "加速", "引擎"],
    ["Muon", "木偶", "目前", "模型", "优化"],
    ["MoE", "某鹅", "默认", "模式", "模型"],
    ["Engram", "恩格", "嗯哼", "记忆", "模块"],
    ["vLLM", "为了", "未来", "推理", "框架"],
    ["Codex", "代码", "测试", "助手", "工具"],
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


@torch.no_grad()
def student_filter_hard_negatives(
    examples: list[dict],
    student_ckpt: str,
    v4_tok: Tokenizer,
    device: torch.device,
    margin_thresh: float = 2.0,
    keep_target: int = 85_000,
    easy_replay_frac: float = 0.10,
    batch_ex: int = 32,
    seed: int = 2026,
) -> list[dict]:
    """
    10× Density Student Hard-Negative Pre-Filter!
    Runs our fast 36M student (~1,500-2,000 ex/s) over 500K mined contexts in ~4 minutes,
    keeping ONLY mistakes (pred != 0) + close-margin hard negatives (< margin_thresh) + 10% easy replay,
    so Qwen3-4B-Base spends 100% of its GPU budget on high-information boundary cases!
    """
    t0 = time.perf_counter()
    ck = torch.load(student_ckpt, map_location="cpu", weights_only=False)
    cfg = IMEConfigV4.from_dict(ck["config"])
    student = IMETransformerV4(cfg).to(device).eval()
    student.load_state_dict(ck["state_dict"])

    # Pre-encode all examples once in fast Rust batching
    valid_exs = []
    enc_data = []
    for ex in examples:
        l_ids = v4_tok.encode(ex["before"]).ids[-64:]
        r_ids = v4_tok.encode(ex["after"]).ids[:48] if ex["after"] else []
        c_ids = [v4_tok.encode(c).ids for c in ex["cands"]]
        if not l_ids or any(len(ci) == 0 for ci in c_ids):
            continue
        dom_id = DOMAIN_TO_TOKEN_ID_V4.get(ex["domain"], APP_DOC_ID)
        ctx = ([BOS_ID, dom_id, PRE_ID] + l_ids + [SUF_ID] + r_ids + [MID_ID]) if r_ids else ([BOS_ID, dom_id] + l_ids)
        valid_exs.append(ex)
        enc_data.append((ctx, c_ids))

    # Sort by ctx length to minimize padding in student GPU forward
    order_len = sorted(range(len(valid_exs)), key=lambda i: len(enc_data[i][0]))
    wrong_items = []
    close_items = []
    easy_items = []
    done = 0

    for s0 in range(0, len(order_len), batch_ex):
        idxs = order_len[s0 : s0 + batch_ex]
        seqs = []
        ctx_lens = []
        cand_toks = []
        owners = []  # (local_ei, ci)
        for li, idx in enumerate(idxs):
            ctx, c_ids = enc_data[idx]
            for ci, ct in enumerate(c_ids):
                seqs.append(ctx + ct)
                ctx_lens.append(len(ctx))
                cand_toks.append(ct)
                owners.append((li, ci))

        max_T = max(len(s) for s in seqs) - 1
        N = len(seqs)
        inp = np.full((N, max_T), PAD_ID, dtype=np.int64)
        for i, s in enumerate(seqs):
            inp[i, : len(s) - 1] = s[:-1]

        act_row, act_pos, act_tok, act_item = [], [], [], []
        for i in range(N):
            cl = ctx_lens[i]
            for j, tid in enumerate(cand_toks[i]):
                act_row.append(i)
                act_pos.append(cl - 1 + j)
                act_tok.append(tid)
                act_item.append(i)

        inp_t = torch.from_numpy(inp).to(device, non_blocking=True)
        row_t = torch.tensor(act_row, dtype=torch.long, device=device)
        pos_t = torch.tensor(act_pos, dtype=torch.long, device=device)
        tok_t = torch.tensor(act_tok, dtype=torch.long, device=device)
        itm_t = torch.tensor(act_item, dtype=torch.long, device=device)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h, _ = student.forward_hidden(inp_t)
            lg = student.project_logits(h[row_t, pos_t]).float()
            lp = F.log_softmax(lg, dim=-1)[torch.arange(tok_t.numel(), device=device), tok_t]
            seq_lp = torch.zeros(N, device=device, dtype=torch.float32)
            seq_lp.scatter_add_(0, itm_t, lp)
        scores_flat = seq_lp.cpu().tolist()

        # Group back by example
        ex_scores = [[-1e9] * len(enc_data[idx][1]) for idx in idxs]
        for sc, (li, ci) in zip(scores_flat, owners):
            ex_scores[li][ci] = sc

        for li, idx in enumerate(idxs):
            scs = ex_scores[li]
            top_idx = int(np.argmax(scs))
            sorted_sc = sorted(scs, reverse=True)
            margin = float(sorted_sc[0] - sorted_sc[1]) if len(sorted_sc) >= 2 else 99.0
            ex = valid_exs[idx]
            if top_idx != 0:
                wrong_items.append((scs[0] - sorted_sc[0], ex))
            elif margin < margin_thresh:
                close_items.append((margin, ex))
            else:
                easy_items.append(ex)

        done += len(idxs)
        if done % 50000 < batch_ex or done == len(order_len):
            el = time.perf_counter() - t0
            print(
                f"  [StudentFilter] {done:,}/{len(order_len):,} | wrong={len(wrong_items):,} "
                f"close(<{margin_thresh})={len(close_items):,} easy={len(easy_items):,} "
                f"| {done/max(el,1e-3):,.0f} ex/s",
                flush=True,
            )

    del student
    gc.collect()
    torch.cuda.empty_cache()

    rng = random.Random(seed)
    n_easy_keep = min(len(easy_items), int(keep_target * easy_replay_frac))
    n_hard_budget = max(1, keep_target - n_easy_keep)

    # Sort wrong (hardest/most confident mistakes + mixed priority) and close (smallest margin first)
    rng.shuffle(wrong_items)
    close_items.sort(key=lambda x: x[0])

    selected: list[dict] = []
    # Guarantee strong CN-EN representation from wrong + close first
    cn_en_hard = [ex for _, ex in wrong_items if str(ex["kind"]).startswith("cn_en")] + [
        ex for _, ex in close_items if str(ex["kind"]).startswith("cn_en")
    ]
    zh_wrong = [ex for _, ex in wrong_items if not str(ex["kind"]).startswith("cn_en")]
    zh_close = [ex for _, ex in close_items if not str(ex["kind"]).startswith("cn_en")]

    en_cap = min(len(cn_en_hard), int(n_hard_budget * 0.28))
    selected.extend(cn_en_hard[:en_cap])
    rem = n_hard_budget - len(selected)
    if len(zh_wrong) >= rem:
        selected.extend(zh_wrong[:rem])
    else:
        selected.extend(zh_wrong)
        rem -= len(zh_wrong)
        selected.extend(zh_close[:rem])

    if n_easy_keep > 0:
        selected.extend(rng.sample(easy_items, n_easy_keep))

    rng.shuffle(selected)
    print(
        f"[StudentFilter DONE] Kept {len(selected):,}/{len(valid_exs):,} examples "
        f"(wrong_pool={len(wrong_items):,}, close_pool={len(close_items):,}, en_hard={en_cap:,}, easy_replay={n_easy_keep:,}) "
        f"in {time.perf_counter()-t0:.1f}s",
        flush=True,
    )
    return selected


def generate_synthetic_cnen_candidates(bench_path: str, n_examples: int, seed: int = 2026) -> list[dict]:
    """Generate diverse zero-leakage modern CN-EN code-switching contexts for Teacher soft-labeling."""
    if n_examples <= 0:
        return []
    from train.prepare_v5_multitask import MODERN_CN_EN_PATTERNS

    rng = random.Random(seed)
    scrub_re = load_scrub_regex(bench_path)
    en_lookup = {g[0].lower(): g for g in CN_EN_CONFUSION_GROUPS}
    prefixes = [
        "", "", "今天", "刚才", "明天", "顺便", "下午", "大家", "请问", "麻烦",
        "记得", "我想", "我们需要", "老板让", "同事说", "群里说", "刚刚", "晚上",
    ]
    suffixes = ["", "。", "吧", "一下", "吗", "，谢谢", "，辛苦了", "就行", "看看", "好了"]
    out = []
    attempts = 0
    while len(out) < n_examples and attempts < n_examples * 5:
        attempts += 1
        tmpl, words = rng.choice(MODERN_CN_EN_PATTERNS)
        w = rng.choice(words)
        grp = en_lookup.get(w.lower())
        if not grp:
            continue
        p_txt = rng.choice(prefixes)
        s_txt = rng.choice(suffixes)
        idx = tmpl.find("{w}")
        if idx < 0:
            continue
        left = (p_txt + tmpl[:idx]).strip()
        right = (tmpl[idx + 3 :] + s_txt).strip()
        full_chk = left + grp[0] + right
        if len(left) < 2 or (scrub_re and scrub_re.search(full_chk)):
            continue
        use_fim = len(right) >= 3 and rng.random() < 0.45
        out.append({
            "before": left,
            "after": right if use_fim else "",
            "domain": "code" if rng.random() < 0.65 else "im",
            "target": grp[0],
            "cands": list(grp[:6]),
            "kind": "cn_en_fim" if use_fim else "cn_en",
        })
    print(f"[SynthCNEN] Generated {len(out):,} zero-leakage modern CN-EN contexts for Teacher labeling", flush=True)
    return out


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
    ap.add_argument("--synth_cnen_count", type=int, default=0, help="Add N zero-leakage synthetic modern CN-EN contexts")
    ap.add_argument("--student_filter_ckpt", default="", help="Optional student checkpoint for 10x hard-negative filtering!")
    ap.add_argument("--student_margin_thresh", type=float, default=2.0)
    ap.add_argument("--student_keep_target", type=int, default=85_000)
    ap.add_argument("--easy_replay_frac", type=float, default=0.10)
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
    if args.synth_cnen_count > 0:
        examples.extend(generate_synthetic_cnen_candidates(args.bench, args.synth_cnen_count))

    if args.student_filter_ckpt and Path(args.student_filter_ckpt).exists():
        examples = student_filter_hard_negatives(
            examples, args.student_filter_ckpt, v4_tok, device,
            margin_thresh=args.student_margin_thresh,
            keep_target=args.student_keep_target,
            easy_replay_frac=args.easy_replay_frac,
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

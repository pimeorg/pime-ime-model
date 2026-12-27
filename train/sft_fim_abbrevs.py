"""
V2 FIM-Focused + CN-EN Abbreviation QAT SFT Pipeline:
  1. Constructs clean word/phrase-boundary FIM sequences where loss is masked ONLY onto
     `<MID> target_span <EOS>` (50x denser FIM gradient + crisp `<EOS>` stop before suffix!).
  2. Enriches standard left-to-right & FIM mixes with high-diversity CN-EN code-switching
     (both spaced and unspaced tech/workplace/daily abbreviations: API, SQL, PR, PPT, PDF,
     Docker, GitHub, Python, bug, KPI, HR, iOS, Wi-Fi, JSON, Excel, etc.).
  3. Stage A: QAT SFT `IME-32.5M-Pro` (~22M tokens, Q4_G32 + W8) -> exports `ime_32m_pro_q4.imebin`.
  4. Stage B: Online Full-Vocab KL Distillation + QAT SFT `IME-5.5M-Nano` (~35M tokens) from the
     upgraded V2 `IME-32.5M-Pro` Teacher -> exports `ime_5m_q4.imebin` and `ime_5m_w8.imebin`.
"""

import argparse
import json
import math
from pathlib import Path
import random
import sys
import time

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
from train.train_teacher import build_param_groups


def generate_rich_cn_en_abbrev_sentences(n: int = 80_000, seed: int = 2026) -> list[tuple[str, int]]:
    """
    Generate diverse, natural CN-EN code-switching sentences covering both spaced
    ("调用后端 API") and unspaced ("调用后端API") styles + everyday FIM-friendly clauses
    (locations, actions, documents, tech terms, English casual phrases).
    """
    rng = random.Random(seed)
    out: list[tuple[str, int]] = []

    # (prefix_options, target_terms, suffix_options, domain_id)
    templates = [
        (["调用后端", "检查一下这个", "排查线上", "调试一下", "接口文档里的", "网关转发的", "重构一下这个"],
         ["API", "REST API", "HTTP API", "JSON", "URL", "SDK", "Token", "Header"],
         ["接口返回 500 了", "超时报错了", "字段对不上", "参数校验没过", "响应太慢了", "文档已经更新", "鉴权失败"],
         APP_CODE_ID),
        (["优化一下这条慢查询", "帮我看下这个", "排查数据库", "写一条", "执行这条", "导出这张表的"],
         ["SQL", "MySQL", "PostgreSQL", "Redis", "SQLite", "index"],
         ["语句执行要十秒", "索引好像没生效", "连接池满了", "查出来数据重复了", "锁表了", "脚本跑一下"],
         APP_CODE_ID),
        (["帮我 review 一下这个", "刚提了一个新的", "帮忙合并一下这个", "看下我提的", "修完 bug 提了个"],
         ["PR", "Pull Request", "commit", "hotfix", "branch", "Issue", "diff"],
         ["，辛苦了", "，没问题就合进 main 吧", "，顺便看下单元测试", "，加了新的测试用例", "，改了三个文件"],
         APP_CODE_ID),
        (["排查一下线上的", "复现不了这个", "终于修好了那个", "刚才测出来一个", "用户反馈了一个", "定位到这个"],
         ["bug", "Bug", "OOM", "crash", "memory leak", "timeout", "404", "502"],
         ["，已经提交修复了", "，看下日志栈信息", "，只在生产环境出现", "，先回滚上个版本", "，影响面不大"],
         APP_CODE_ID),
        (["重启一下服务器上的", "本地起一个", "构建完新的", "看下这个", "部署到测试环境的"],
         ["Docker", "Kubernetes", "Pod", "Nginx", "Linux", "SSH", "CI/CD"],
         ["容器一直起不来", "镜像体积太大了", "日志里报权限错误", "端口被占用了", "配置改完重启下"],
         APP_CODE_ID),
        (["把最新代码推到", "仓库托管在", "去查一下", "代码已经同步到", "克隆一下"],
         ["GitHub", "GitLab", "Git", "main", "dev"],
         ["仓库里了", "上跑一下 Actions", "看下提交记录", "分支再拉一次代码", "上面建个新项目"],
         APP_CODE_ID),
        (["帮我用", "我准备用", "打算用", "团队现在主要用", "重写成"],
         ["Python", "Rust", "C++", "Go", "TypeScript", "JavaScript", "React", "Vue", "Node.js", "PyTorch", "WASM"],
         ["写一个数据分析脚本", "写个小工具处理一下", "跑一下基准测试", "把核心推理引擎重写了", "做个跨端原型"],
         APP_CODE_ID),
        (["明天汇报要用的", "老板让我改一下这份", "帮我美化一下这个", "把最新的", "发我一份那个"],
         ["PPT", "PDF", "Word", "Excel", "PRD", "Markdown", "Figma", "Notion"],
         ["发我邮箱里", "我已经改完发群里了", "转成 PDF 导出一下", "还差两页数据图表", "麻烦帮忙 check 一下"],
         APP_IM_ID),
        (["这季度的业绩", "年终考核的", "下个季度的", "团队对齐一下", "老板重新定了"],
         ["KPI", "OKR", "roadmap", "deadline", "timeline", "budget", "ROI"],
         ["有点紧张，得抓紧推进", "下午三点开会同步", "基本已经达标了", "需要产品和研发一起评审"],
         APP_IM_ID),
        (["我刚把简历发给", "下午约了", "刚收到", "麻烦联系一下", "跟进一下"],
         ["HR", "offer", "interview", "email", "mail", "Boss", "PM"],
         ["，等通知面试时间", "，确认一下入职材料", "，看看薪资方案", "，回复一下邮件"],
         APP_IM_ID),
        (["开发苹果手机", "在电脑上装", "兼容一下", "打包发布到", "升级到最新版"],
         ["iOS", "macOS", "Windows", "Android", "iPhone", "Mac", "iPad", "Chrome", "VS Code"],
         ["应用的时候注意内存限制", "系统上跑得非常流畅", "客户端已经提审了", "快捷键用起来很顺手"],
         APP_CODE_ID),
        (["今天下午去", "下班顺路去", "周末打算去", "待会儿一起去", "晚上约了朋友去"],
         ["星巴克", "瑞幸", "楼下咖啡店", "商场", "公园", "公司楼下", "食堂", "餐厅", "健身房", "电影院", "机场", "高铁站", "Starbucks"],
         ["喝杯咖啡", "吃顿晚饭", "逛一逛", "聊会儿天", "买杯冰美式", "吃午饭", "坐一会儿"],
         APP_IM_ID),
        (["明天上午十点在", "下午三点在", "一会儿在", "周一下午在"],
         ["会议室", "三楼会议室", "大会议室", "腾讯会议", "飞书会议", "工位", "办公室", "Zoom"],
         ["开会讨论方案", "同步一下项目进度", "评审需求文档", "开周会", "对齐排期"],
         APP_IM_ID),
        (["请把这份", "麻烦把刚才那份", "帮我把这份", "请把最新的"],
         ["文件", "文档", "报告", "合同", "简历", "报价单", "PPT", "PDF", "Excel 表格", "会议纪要"],
         ["发我邮箱", "发到我微信上", "打印两份出来", "发群里大家一起看", "归档保存一下"],
         APP_IM_ID),
        (["这个人工智能", "开源大模型", "本地部署的", "用这个最新的"],
         ["AI", "LLM", "ChatGPT", "Claude", "Gemini", "Agent", "GPU", "RTX 5060"],
         ["助手回答得非常准确", "工具写代码效率高多了", "推理速度很快", "模型体积只有几兆"],
         APP_IM_ID),
        (["I want to ", "Let's ", "Could you ", "Please ", "We need to "],
         ["grab", "buy", "drink", "order", "review", "fix", "deploy", "test", "update", "merge", "check", "send"],
         [" a cup of coffee", " this pull request", " the new release", " the API endpoint", " the SQL query", " the report before Friday", " a quick meeting"],
         APP_IM_ID),
    ]

    for _ in range(n):
        prefs, targets, sufs, dom = rng.choice(templates)
        p = rng.choice(prefs)
        t = rng.choice(targets)
        s = rng.choice(sufs)
        # Mix both spaced and unspaced CN-EN boundaries naturally!
        if not p.endswith(" ") and p[-1] > "\x7f" and t[0].isascii():
            sp1 = " " if rng.random() < 0.65 else ""
        else:
            sp1 = ""
        if t[-1].isascii() and s and not s.startswith(" ") and s[0] > "\x7f" and s[0] not in "，。！？、：；":
            sp2 = " " if rng.random() < 0.65 else ""
        else:
            sp2 = ""
        text = f"{p}{sp1}{t}{sp2}{s}"
        out.append((text, dom))
    return out


class MixedFIMSFTDataset:
    """
    On-the-fly high-throughput producer of:
      - 50% Word/Phrase-Boundary FIM sequences with `<MID>`-ONLY loss masking!
      - 50% Standard Causal LM sequences (organic corpus + CN-EN abbreviation pack)
    """

    def __init__(
        self,
        organic_jsonl: str,
        tokenizer_path: str,
        seq_len: int = 128,
        max_organic_docs: int = 350_000,
        syn_docs: int = 80_000,
        fim_ratio: float = 0.50,
        seed: int = 2026,
    ):
        self.tok = Tokenizer.from_file(tokenizer_path)
        self.seq_len = seq_len
        self.fim_ratio = fim_ratio
        self.rng = random.Random(seed)

        # Build set of byte-fallback token IDs (16..271) so FIM NEVER splits mid-UTF-8 char!
        self.byte_ids = set(range(16, 272))

        t0 = time.perf_counter()
        raw_texts = []
        raw_doms = []

        # 1. Load diverse organic docs from train.jsonl
        with open(organic_jsonl, "r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                if i >= max_organic_docs:
                    break
                obj = json.loads(line)
                txt = obj.get("text", "")
                if 10 <= len(txt) <= 260:
                    raw_texts.append(txt)
                    raw_doms.append(DOMAIN_TO_TOKEN_ID.get(obj.get("domain", "doc"), APP_DOC_ID))

        # 2. Add rich CN-EN abbreviation & FIM-friendly natural sentences
        syn = generate_rich_cn_en_abbrev_sentences(n=syn_docs, seed=seed)
        for txt, dom in syn:
            raw_texts.append(txt)
            raw_doms.append(dom)

        print(f"[SFT Data] Tokenizing {len(raw_texts):,} docs ({len(raw_texts)-len(syn):,} organic + {len(syn):,} CN-EN abbrev)...", flush=True)
        self.docs: list[tuple[list[int], int]] = []
        bs = 4096
        for i in range(0, len(raw_texts), bs):
            encs = self.tok.encode_batch(raw_texts[i : i + bs])
            for enc, dom in zip(encs, raw_doms[i : i + bs]):
                ids = enc.ids
                if 6 <= len(ids) <= seq_len - 8:
                    self.docs.append((ids, dom))
        self.rng.shuffle(self.docs)
        self.cursor = 0
        print(f"[SFT Data] Ready {len(self.docs):,} clean sequences in {time.perf_counter()-t0:.1f}s", flush=True)

    def _safe_split_positions(self, ids: list[int]) -> list[int]:
        """Positions i where ids[i] is NOT a mid-character UTF-8 byte continuation."""
        # Valid boundaries are indices where token is not a byte token (or start of UTF-8 char)
        return [i for i in range(len(ids) + 1) if i == 0 or i == len(ids) or ids[i] not in self.byte_ids]

    def _make_fim_sample(self, ids: list[int], dom_id: int) -> tuple[list[int], list[int]]:
        """
        Build `<BOS> [<APP>] <PRE> left <SUF> right <MID> mid <EOS>`
        Returns (input_ids, target_labels) where target_labels is `-100` for ALL prefix/suffix tokens
        and active ONLY on `mid + [EOS]`!
        """
        n = len(ids)
        if n < 8:
            return self._make_causal_sample(ids, dom_id)

        # Pick realistic IME cursor-fill span length: mostly 1..3 tokens, up to 5 tokens
        r = self.rng.random()
        if r < 0.35:
            span = 1
        elif r < 0.70:
            span = 2
        elif r < 0.88:
            span = 3
        else:
            span = min(5, max(2, n // 4))

        valid_starts = [i for i in range(2, n - span - 1) if ids[i] not in self.byte_ids and ids[i + span] not in self.byte_ids]
        if not valid_starts:
            return self._make_causal_sample(ids, dom_id)

        st = self.rng.choice(valid_starts)
        left = ids[:st]
        mid = ids[st : st + span]
        right = ids[st + span :]

        prefix = [BOS_ID]
        if self.rng.random() < 0.85:
            prefix.append(dom_id)
        prefix = prefix + [PRE_ID] + left + [SUF_ID] + right + [MID_ID]
        full = prefix + mid + [EOS_ID]
        if len(full) > self.seq_len + 1:
            return self._make_causal_sample(ids, dom_id)

        inp = full[:-1]
        # Target at index t predicts full[t+1].
        # Mask everything before `<MID>` so ONLY predicting `mid[0]..mid[-1], EOS` gets loss!
        mid_tok_pos = len(prefix) - 1  # index of <MID> in `inp`
        lbl = [-100] * len(inp)
        for j in range(mid_tok_pos, len(inp)):
            lbl[j] = full[j + 1]
        return inp, lbl

    def _make_causal_sample(self, ids: list[int], dom_id: int) -> tuple[list[int], list[int]]:
        seq = [BOS_ID]
        if self.rng.random() < 0.85:
            seq.append(dom_id)
        seq = (seq + ids + [EOS_ID])[: self.seq_len + 1]
        inp = seq[:-1]
        lbl = seq[1:]
        # Don't compute loss on predicting the domain tag right after BOS
        if len(lbl) > 1 and lbl[0] in (APP_IM_ID, APP_DOC_ID, APP_CODE_ID, APP_SEARCH_ID):
            lbl[0] = -100
        return inp, lbl

    def next_batch(self, batch_size: int, device: torch.device):
        inps = np.full((batch_size, self.seq_len), PAD_ID, dtype=np.int64)
        lbls = np.full((batch_size, self.seq_len), -100, dtype=np.int64)
        lbls2 = np.full((batch_size, self.seq_len), -100, dtype=np.int64)

        for b in range(batch_size):
            if self.cursor >= len(self.docs):
                self.rng.shuffle(self.docs)
                self.cursor = 0
            ids, dom = self.docs[self.cursor]
            self.cursor += 1

            # Pack 1-3 short samples into seq_len? No — single clean padded sequence guarantees
            # zero cross-document attention leakage in FIM! (Each doc is ~30-90 tokens, super clean.)
            if self.rng.random() < self.fim_ratio:
                inp, lbl = self._make_fim_sample(ids, dom)
            else:
                inp, lbl = self._make_causal_sample(ids, dom)
            L = min(len(inp), self.seq_len)
            inps[b, :L] = inp[:L]
            lbls[b, :L] = lbl[:L]
            # MTP t+2 target (only where both t+1 and t+2 are valid targets)
            for j in range(L - 1):
                if lbl[j] != -100 and lbl[j + 1] != -100:
                    lbls2[b, j] = lbl[j + 1]

        return (
            torch.from_numpy(inps).to(device, non_blocking=True),
            torch.from_numpy(lbls).to(device, non_blocking=True),
            torch.from_numpy(lbls2).to(device, non_blocking=True),
        )


def run_pro_sft(args, ds: MixedFIMSFTDataset, device: torch.device) -> Path:
    print("\n================ STAGE A: IME-32.5M-Pro V2 FIM+Abbrev QAT SFT ================", flush=True)
    ckpt = torch.load(args.pro_ckpt, map_location="cpu", weights_only=True)
    cfg = IMEConfig.from_dict(ckpt["config"])
    model = IMETransformer(cfg).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.enable_qat("q4_g32", "w8")

    opt = torch.optim.AdamW(build_param_groups(model, 0.05), lr=args.pro_lr, betas=(0.9, 0.95), fused=True)
    steps = args.pro_steps
    B, GA = 64, 2
    t0 = time.perf_counter()
    t_log = t0
    run_loss = 0.0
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
        step_loss = 0.0
        for _ in range(GA):
            x, y, _ = ds.next_batch(B, device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h = model.forward_hidden(x).reshape(-1, cfg.hidden_dim)
                yf = y.reshape(-1)
                valid = yf != -100
                if valid.any():
                    hv = h[valid]
                    yv = yf[valid]
                    # Only project logits for ACTIVE (non-masked) tokens! HUGE speedup & low VRAM!
                    logits_v = model.project_logits(hv)
                    loss = F.cross_entropy(logits_v, yv) / GA
                else:
                    loss = torch.zeros((), device=device, requires_grad=True)
            loss.backward()
            step_loss += loss.item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        run_loss += step_loss
        log_n += 1
        if (step + 1) % 50 == 0 or step == 0:
            now = time.perf_counter()
            sps = log_n / max(now - t_log, 1e-6)
            eta = (steps - step - 1) / max(sps, 1e-6) / 60.0
            print(f"[Pro-V2-SFT] step {step+1:4d}/{steps} | loss={run_loss/log_n:.4f} lr={lr:.2e} {sps:.2f} step/s ETA={eta:.1f}m", flush=True)
            run_loss = 0.0
            log_n = 0
            t_log = now

    out_ckpt = Path("artifacts/pro_qat/pro_qat_v2.pt")
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": cfg.to_dict(), "state_dict": model.state_dict()}, out_ckpt)
    model.cpu().eval()
    info = export_imebin(model, args.tokenizer, "artifacts/export/ime_32m_pro_q4.imebin", quant_mode=QUANT_Q4_G32)
    print(f"[Pro-V2 Exported] {info} in {(time.perf_counter()-t0)/60:.1f}m", flush=True)
    del model, opt
    torch.cuda.empty_cache()
    return out_ckpt


def run_nano_sft(args, teacher_ckpt: Path, ds: MixedFIMSFTDataset, device: torch.device):
    print("\n================ STAGE B: IME-5.5M-Nano V2 Online-Distill FIM+Abbrev QAT SFT ================", flush=True)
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

    opt = torch.optim.AdamW(build_param_groups(student, 0.05), lr=args.nano_lr, betas=(0.9, 0.95), fused=True)
    steps = args.nano_steps
    B, GA = 64, 2
    tau = 2.0
    t0 = time.perf_counter()
    t_log = t0
    r_ce = r_kl = 0.0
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
        sc = sk = 0.0
        for _ in range(GA):
            x, y1, y2 = ds.next_batch(B, device)
            yf1 = y1.reshape(-1)
            yf2 = y2.reshape(-1)
            valid1 = yf1 != -100
            valid2 = yf2 != -100

            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                ht = teacher.forward_hidden(x).reshape(-1, t_cfg.hidden_dim)
                t_logits_v = teacher.project_logits(ht[valid1])
                log_pt = F.log_softmax(t_logits_v.float() / tau, dim=-1)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                hs = student.forward_hidden(x).reshape(-1, s_cfg.hidden_dim)
                s_logits_v = student.project_logits(hs[valid1])
                loss_ce = F.cross_entropy(s_logits_v, yf1[valid1])
                log_ps = F.log_softmax(s_logits_v.float() / tau, dim=-1)
                loss_kl = F.kl_div(log_ps, log_pt, reduction="batchmean", log_target=True) * (tau * tau)

                loss_mtp = torch.zeros((), device=device)
                if valid2.any() and s_cfg.mtp_heads >= 1:
                    m1_v = student.project_mtp_logits(hs[valid2], 0)
                    loss_mtp = 0.15 * F.cross_entropy(m1_v, yf2[valid2])

                total_loss = (0.35 * loss_ce + 0.65 * loss_kl + loss_mtp) / GA

            total_loss.backward()
            sc += loss_ce.item() / GA
            sk += loss_kl.item() / GA

        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt.step()

        r_ce += sc
        r_kl += sk
        log_n += 1
        if (step + 1) % 50 == 0 or step == 0:
            now = time.perf_counter()
            sps = log_n / max(now - t_log, 1e-6)
            eta = (steps - step - 1) / max(sps, 1e-6) / 60.0
            print(
                f"[Nano-V2-SFT] step {step+1:4d}/{steps} | ce={r_ce/log_n:.4f} kl={r_kl/log_n:.4f} "
                f"lr={lr:.2e} {sps:.2f} step/s ETA={eta:.1f}m",
                flush=True,
            )
            r_ce = r_kl = 0.0
            log_n = 0
            t_log = now

    out_ckpt = Path("artifacts/student/student_qat_v2.pt")
    torch.save({"config": s_cfg.to_dict(), "state_dict": student.state_dict()}, out_ckpt)
    student.cpu().eval()
    info_q4 = export_imebin(student, args.tokenizer, "artifacts/export/ime_5m_q4.imebin", quant_mode=QUANT_Q4_G32)
    info_w8 = export_imebin(student, args.tokenizer, "artifacts/export/ime_5m_w8.imebin", quant_mode=QUANT_W8)
    print(f"[Nano-V2 Exported Q4] {info_q4}", flush=True)
    print(f"[Nano-V2 Exported W8] {info_w8}", flush=True)
    print(f"[Nano-V2 DONE] in {(time.perf_counter()-t0)/60:.1f}m", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_jsonl", default="artifacts/corpus/train.jsonl")
    ap.add_argument("--tokenizer", default="artifacts/tokenizer.json")
    ap.add_argument("--pro_ckpt", default="artifacts/pro_qat/pro_qat_best.pt")
    ap.add_argument("--nano_ckpt", default="artifacts/student/student_qat_best.pt")
    ap.add_argument("--pro_steps", type=int, default=1200)
    ap.add_argument("--nano_steps", type=int, default=1800)
    ap.add_argument("--pro_lr", type=float, default=1.2e-4)
    ap.add_argument("--nano_lr", type=float, default=3.0e-4)
    args = ap.parse_args()

    torch.manual_seed(2026)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")

    ds = MixedFIMSFTDataset(
        args.train_jsonl,
        args.tokenizer,
        seq_len=128,
        max_organic_docs=350_000,
        syn_docs=80_000,
        fim_ratio=0.50,
    )
    pro_v2_ckpt = run_pro_sft(args, ds, device)
    run_nano_sft(args, pro_v2_ckpt, ds, device)
    print("ALL_V2_SFT_DONE", flush=True)


if __name__ == "__main__":
    main()

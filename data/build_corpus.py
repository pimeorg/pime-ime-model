"""
Multi-source Chinese + English + Code-Switching IME Corpus Builder (hf-mirror CDN).
Uses huggingface_hub (resolve/main) with zero 403s, local caching, PII scrubbing,
global xxhash64 dedup, stratified held-out splits BEFORE upsampling, and high-density
synthetic CN-EN chat/workplace/tech/search data.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import gzip
import json
import os
from pathlib import Path
import random
import re
import time
import unicodedata

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

from huggingface_hub import HfApi, hf_hub_download
import pyarrow.parquet as pq
import xxhash

# Regexes for language detection, cleaning, and strict PII protection
RE_CJK = re.compile(r"[\u4e00-\u9fff]")
RE_EN_WORD = re.compile(r"[A-Za-z]{2,}")
RE_URL = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
RE_EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
RE_CN_PHONE = re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)")
RE_CN_ID = re.compile(r"(?<!\d)[1-9]\d{5}(19|20)\d{2}(0[1-9]|1[0-2])(0[1-9]|[12]\d|3[01])\d{3}[\dXx](?!\d)")
RE_LONG_DIGITS = re.compile(r"(?<!\d)\d{9,}(?!\d)")
RE_IPV4 = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
RE_HTML = re.compile(r"<[^>]{1,80}>")
RE_MULTI_SPACE = re.compile(r"[ \t]{2,}")
RE_REPEAT_CHAR = re.compile(r"(.)\1{6,}")
RE_BAD_PREFIX = re.compile(r"^(作为一名?AI|作为一个人工智能|As an AI language model|I'm sorry, as an AI)", re.IGNORECASE)


def clean_and_classify(text: str) -> tuple[str, str] | None:
    if not text or not isinstance(text, str):
        return None
    text = unicodedata.normalize("NFC", text).strip()
    if len(text) < 8:
        return None
    if RE_BAD_PREFIX.match(text):
        return None
    if RE_CN_PHONE.search(text) or RE_CN_ID.search(text) or RE_EMAIL.search(text) or RE_LONG_DIGITS.search(text):
        return None
    if RE_IPV4.search(text):
        return None
    if "```" in text and text.count("```") >= 2 and len(text) > 300:
        return None

    text = RE_URL.sub("", text)
    text = RE_HTML.sub("", text)
    text = text.replace("\u3000", " ").replace("\r\n", "\n").replace("\r", "\n")
    text = RE_MULTI_SPACE.sub(" ", text)
    text = re.sub(r"\n{2,}", "\n", text).strip()

    if len(text) < 8 or len(text) > 420:
        return None
    if RE_REPEAT_CHAR.search(text):
        return None
    if text.count("|") >= 6 or text.count("\t") >= 4:
        return None
    if len(set(text)) < min(6, len(text) // 3):
        return None

    n_cjk = len(RE_CJK.findall(text))
    en_words = RE_EN_WORD.findall(text)
    n_en_chars = sum(len(w) for w in en_words)
    n_alpha = n_cjk + n_en_chars
    if n_alpha < 5 or (n_alpha / len(text)) < 0.35:
        return None

    if n_cjk >= 3 and len(en_words) >= 1 and n_en_chars >= 2:
        return text, "mixed"
    if n_cjk >= 4 and n_cjk >= n_en_chars:
        return text, "zh"
    if n_en_chars >= 12 and n_cjk == 0:
        ascii_letters = sum(1 for c in text if "a" <= c.lower() <= "z")
        if ascii_letters / max(1, len(text)) >= 0.55:
            return text, "en"
    return None


def split_into_ime_chunks(raw_text: str, max_len: int = 320, max_chunks: int = 4) -> list[str]:
    if not raw_text or not isinstance(raw_text, str):
        return []
    raw_text = raw_text.strip()
    if len(raw_text) <= max_len:
        return [raw_text]
    paras = [p.strip() for p in re.split(r"\n+", raw_text) if len(p.strip()) >= 12]
    chunks = []
    cur = ""
    for p in paras:
        if len(p) > max_len:
            sents = re.split(r"(?<=[。！？!?\.])\s*", p)
            for s in sents:
                s = s.strip()
                if not s:
                    continue
                if len(cur) + len(s) + 1 <= max_len:
                    cur = (cur + " " + s).strip() if cur and cur[-1].isascii() and s[0].isascii() else (cur + s)
                else:
                    if len(cur) >= 16:
                        chunks.append(cur)
                        if len(chunks) >= max_chunks:
                            return chunks
                    cur = s[:max_len]
        else:
            if len(cur) + len(p) + 1 <= max_len:
                cur = (cur + "\n" + p).strip() if cur else p
            else:
                if len(cur) >= 16:
                    chunks.append(cur)
                    if len(chunks) >= max_chunks:
                        return chunks
                cur = p
    if len(cur) >= 16 and len(chunks) < max_chunks:
        chunks.append(cur)
    return chunks


def generate_synthetic_ime_mixed(seed: int = 2026) -> list[tuple[str, str, str]]:
    rng = random.Random(seed)
    out = []

    people = ["老板", "产品经理", "测试同学", "前端", "后端", "设计师", "同事", "朋友", "组长", "客户", "HR", "Alex", "Kevin", "Lucy", "Tom"]
    times = ["今天上午", "今天下午", "等会儿", "待会儿", "明天早上", "下周一", "今晚", "刚刚", "这周内", "马上", "晚点", "下班前"]
    work_verbs = [
        ("帮我 review 一下这个 PR", "code"),
        ("把最新的 PPT 发我一份", "im"),
        ("用 Excel 拉一下这周的数据", "im"),
        ("开个 quick sync 同步一下进度", "im"),
        ("把 PRD 文档里的需求再 confirm 一下", "im"),
        ("发个 email 给客户对齐一下 timeline", "im"),
        ("这个 deadline 有点紧，可能要加班", "im"),
        ("在飞书上 ping 我一下就行", "im"),
        ("帮我把这份 PDF 转成 Word 发过来", "im"),
        ("这个 KPI 指标下季度还要再调", "im"),
        ("刚才开会讨论了 Q3 的 roadmap", "im"),
        ("简历和 portfolio 我已经上传到网盘了", "im"),
        ("刚拿到两个 offer，正在纠结选哪个", "im"),
        ("你把 Figma 链接发群里，大家一起看", "im"),
        ("麻烦帮我 check 一下这个合同的细节", "im"),
        ("周报我写好了，放在 Notion 里了", "im"),
        ("下班顺路去 Starbucks 买杯冰 latte", "im"),
        ("连一下公司的 Wi-Fi，流量快用完了", "im"),
        ("手机换了新 iPhone，数据还在同步", "im"),
        ("周末去看看展顺便拍点 Vlog", "im"),
        ("这首歌的 BGM 特别好听，收藏了", "im"),
        ("我把照片打包发你微信，记得点原图", "im"),
        ("这个游戏在 Steam 上打折了，要不要一起玩", "im"),
        ("刚才收到一封英文 mail，帮我看看怎么回复", "im"),
        ("用 ChatGPT 润色了一下英文邮件，通顺多了", "im"),
        ("今天用 AI 工具把方案初稿写完了", "im"),
    ]
    dev_actions = [
        ("用 Python 写个脚本批量处理 CSV", "code"),
        ("Docker 容器一直起不来，看下 logs", "code"),
        ("这个 API 接口突然返回 500 了", "code"),
        ("Git rebase 的时候遇到好几个 conflict", "code"),
        ("在 Linux 服务器上跑一下 benchmark", "code"),
        ("CUDA 显存 OOM 了，把 batch size 调小试试", "code"),
        ("前端 React 组件渲染太卡，排查下 re-render", "code"),
        ("后端把 JSON 字段名改了导致解析报错", "code"),
        ("MySQL 慢查询加个联合 index 速度快了十倍", "code"),
        ("Redis 缓存穿透了，先加个布隆过滤器", "code"),
        ("用 Rust 重写核心模块后延迟降到了 1ms", "code"),
        ("编译成 WASM 放到浏览器里直接跑起来了", "code"),
        ("TypeScript 类型定义报错，检查下 tsconfig", "code"),
        ("配好了 GitHub Actions 的 CI/CD 流水线", "code"),
        ("本地用 uv 管理 Python 虚拟环境太快了", "code"),
        ("VS Code 装完插件后写代码顺手很多", "code"),
        ("Windows 和 macOS 上都要跑通单元测试", "code"),
        ("iOS 键盘扩展内存限制很严格，必须用 mmap", "code"),
        ("Android 端用 NDK 编译 ARM64 NEON 版本", "code"),
        ("这个 bug 复现步骤我写到 GitHub Issue 里了", "code"),
        ("刚才提了个 hotfix commit，帮忙合并到 main 分支", "code"),
        ("SSH 连不上测试机，检查一下端口和防火墙", "code"),
        ("PyTorch 开启 BF16 混合精度后速度翻倍", "code"),
        ("Nginx 反向代理配置加上了 HTTPS 证书", "code"),
        ("SQLite 用来做本地持久化缓存非常轻量", "code"),
        ("把模型量化成 INT4 体积缩小了四倍", "code"),
        ("Kubernetes 里的 Pod 一直在 CrashLoopBackOff", "code"),
        ("写了个正则表达式清洗文本里的异常字符", "code"),
        ("抓包看了一下 HTTP Header 少了 Authorization", "code"),
        ("Markdown 表格渲染对齐有点问题，改一下", "code"),
    ]
    search_queries = [
        "Python 读取 Excel 文件", "Python 怎么安装 PyTorch CUDA", "Git 撤销上次 commit",
        "Docker 删除无用镜像命令", "Windows 11 快捷键截屏", "macOS 怎么显示隐藏文件",
        "iPhone 电池健康怎么看", "VS Code 格式化代码快捷键", "Nginx 怎么配置反向代理",
        "Linux 查看端口占用命令", "Excel VLOOKUP 怎么用", "PDF 怎么合并成一个文件",
        "PPT 免费模板下载", "JSON 在线格式化工具", "SSH 免密登录配置教程",
        "React useEffect 依赖数组", "TypeScript interface 和 type 区别", "MySQL 查看表结构命令",
        "Chrome 清除缓存快捷键", "Markdown 语法大全", "北京明天天气怎么样",
        "上海迪士尼门票多少钱", "附近好吃的火锅推荐", "咖啡喝多了睡不着怎么办",
        "RTX 5060 显存多大", "AI 输入法推荐", "中英混输输入法怎么设置",
        "微信电脑版聊天记录在哪", "支付宝怎么解绑银行卡", "高铁票提前几天开售",
    ]
    closings = ["", "，辛苦了", "，谢啦！", "，有空看下", "，回头聊", "，收到请回复", "，非常感谢", "，没问题吧？", "，你觉得呢？", "，先这样！", "，我先去测试一下", "，搞定后告诉我"]

    for _ in range(18000):
        t = rng.choice(times)
        p = rng.choice(people)
        act, dom = rng.choice(work_verbs if rng.random() < 0.5 else dev_actions)
        c = rng.choice(closings)
        style = rng.randint(0, 4)
        if style == 0:
            s = f"{t}{act}{c}"
        elif style == 1:
            s = f"{p}说{t}{act}{c}"
        elif style == 2:
            s = f"你好，{act}{c}"
        elif style == 3:
            act2, _ = rng.choice(work_verbs if dom == "im" else dev_actions)
            s = f"{t}{act}，然后{act2}。"
        else:
            s = f"麻烦{p}{t}{act}{c}"
        out.append((s, dom, "mixed"))

    prefixes = ["", "请问", "怎么", "如何", "求推荐"]
    for q in search_queries:
        out.append((q, "search", "mixed" if RE_EN_WORD.search(q) else "zh"))
        for _ in range(30):
            pref = rng.choice(prefixes)
            if pref and not q.startswith(pref):
                out.append((f"{pref} {q}" if q[0].isascii() else f"{pref}{q}", "search", "mixed" if RE_EN_WORD.search(q) else "zh"))

    return out


def process_zhihu(files: list[Path], max_records: int):
    count = 0
    for pf in files:
        table = pq.read_table(pf, columns=["INSTRUCTION", "RESPONSE"])
        for q, a in zip(table["INSTRUCTION"].to_pylist(), table["RESPONSE"].to_pylist()):
            if count >= max_records:
                return
            if q and isinstance(q, str) and len(q.strip()) >= 5:
                yield q.strip(), "search"
                count += 1
            if a and isinstance(a, str):
                for ch in split_into_ime_chunks(a, max_len=300, max_chunks=3):
                    yield ch, "im" if len(ch) < 120 else "doc"
                    count += 1
                    if count >= max_records:
                        return


def process_belle_json(files: list[Path], max_records: int):
    count = 0
    for jf in files:
        with open(jf, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if count >= max_records:
                    return
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                inst = obj.get("instruction", "") or ""
                inp = obj.get("input", "") or ""
                out = obj.get("output", "") or ""
                user_txt = f"{inst}\n{inp}".strip()
                if len(user_txt) >= 6:
                    yield user_txt[:300], "im"
                    count += 1
                if out and len(out) <= 260:
                    yield out, "doc"
                    count += 1


def process_coig_p(files: list[Path], max_records: int):
    count = 0
    for pf in files:
        table = pq.read_table(pf, columns=["conversations", "domain"])
        for convs, dom in zip(table["conversations"].to_pylist(), table["domain"].to_pylist()):
            if count >= max_records:
                return
            dom_tag = "code" if (dom and "code" in str(dom).lower()) else "im"
            if isinstance(convs, list):
                for turn in convs:
                    if not isinstance(turn, dict):
                        continue
                    role = str(turn.get("from", "")).lower()
                    val = turn.get("value", "")
                    if not val:
                        continue
                    if role in ("human", "user"):
                        for ch in split_into_ime_chunks(val, max_len=280, max_chunks=2):
                            yield ch, dom_tag
                            count += 1
                    elif len(val) <= 240:
                        yield val, "doc" if dom_tag != "code" else "code"
                        count += 1
                    if count >= max_records:
                        return


def process_sharegpt_jsonl(files: list[Path], max_records: int):
    count = 0
    for jf in files:
        with open(jf, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if count >= max_records:
                    return
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                convs = obj.get("conversations", [])
                if isinstance(convs, list):
                    for turn in convs:
                        if not isinstance(turn, dict):
                            continue
                        role = str(turn.get("from", "")).lower()
                        val = turn.get("value", "")
                        if not val:
                            continue
                        if role in ("human", "user"):
                            for ch in split_into_ime_chunks(val, max_len=280, max_chunks=2):
                                yield ch, "im"
                                count += 1
                        elif len(val) <= 220:
                            yield val, "doc"
                            count += 1
                        if count >= max_records:
                            return


def process_ultrafineweb(files: list[Path], max_records: int):
    count = 0
    for pf in files:
        table = pq.read_table(pf, columns=["content"])
        for txt in table["content"].to_pylist():
            if count >= max_records:
                return
            if not txt or not isinstance(txt, str):
                continue
            for ch in split_into_ime_chunks(txt, max_len=320, max_chunks=4):
                yield ch, "doc"
                count += 1
                if count >= max_records:
                    return


def process_ultrachat(files: list[Path], max_records: int):
    count = 0
    for pf in files:
        table = pq.read_table(pf, columns=["prompt", "messages"])
        for prompt, msgs in zip(table["prompt"].to_pylist(), table["messages"].to_pylist()):
            if count >= max_records:
                return
            if prompt and isinstance(prompt, str):
                yield prompt[:300], "im"
                count += 1
            if isinstance(msgs, list):
                for m in msgs:
                    if isinstance(m, dict) and m.get("role") == "user" and m.get("content"):
                        yield str(m["content"])[:300], "im"
                        count += 1
                        if count >= max_records:
                            return


def process_oasst2_gz(files: list[Path], max_records: int):
    count = 0
    for gf in files:
        with gzip.open(gf, "rt", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if count >= max_records:
                    return
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                lang = obj.get("lang", "")
                if lang not in ("en", "zh", "zh-cn", "zh-tw"):
                    continue
                txt = obj.get("text", "")
                if not txt:
                    continue
                if obj.get("role") == "prompter":
                    for ch in split_into_ime_chunks(txt, max_len=280, max_chunks=2):
                        yield ch, "im"
                        count += 1
                elif len(txt) <= 220:
                    yield txt, "doc"
                    count += 1


def process_codefeedback_jsonl(files: list[Path], max_records: int):
    count = 0
    for jf in files:
        with open(jf, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if count >= max_records:
                    return
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                q = obj.get("query", "")
                a = obj.get("answer", "")
                if q and isinstance(q, str):
                    for ch in split_into_ime_chunks(q, max_len=300, max_chunks=2):
                        yield ch, "code"
                        count += 1
                if a and isinstance(a, str):
                    head = a.split("```")[0].strip()
                    if 20 <= len(head) <= 280:
                        yield head, "code"
                        count += 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw_dir", default="raw_data")
    ap.add_argument("--out_dir", default="artifacts/corpus")
    ap.add_argument("--mixed_upsample", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    api = HfApi(endpoint=os.environ.get("HF_ENDPOINT", "https://hf-mirror.com"))

    # (name, repo_id, file_filter_fn, max_files, max_records, proc_fn)
    source_specs = [
        ("zhihu", "wangrui6/Zhihu-KOL", lambda p: p.endswith(".parquet"), 5, 700_000, process_zhihu),
        ("coig_p", "m-a-p/COIG-P", lambda p: p.endswith(".parquet"), 4, 320_000, process_coig_p),
        ("sharegpt", "shibing624/sharegpt_gpt4", lambda p: p.endswith(".jsonl"), 3, 200_000, process_sharegpt_jsonl),
        ("belle", "BelleGroup/train_2M_CN", lambda p: p.endswith(".json"), 1, 500_000, process_belle_json),
        ("ufw_zh", "openbmb/Ultra-FineWeb", lambda p: "ultrafineweb_zh" in p and p.endswith(".parquet"), 5, 700_000, process_ultrafineweb),
        ("ufw_en", "openbmb/Ultra-FineWeb", lambda p: "ultrafineweb_en" in p and p.endswith(".parquet"), 3, 450_000, process_ultrafineweb),
        ("ultrachat", "HuggingFaceH4/ultrachat_200k", lambda p: "train_sft" in p and p.endswith(".parquet"), 3, 250_000, process_ultrachat),
        ("oasst2", "OpenAssistant/oasst2", lambda p: "all.messages.jsonl.gz" in p, 1, 120_000, process_oasst2_gz),
        ("codefb", "m-a-p/CodeFeedback-Filtered-Instruction", lambda p: p.endswith(".jsonl"), 1, 150_000, process_codefeedback_jsonl),
    ]

    print("[1/3] Discovering & downloading files via hf-mirror CDN...", flush=True)
    t0 = time.perf_counter()
    repo_files_cache: dict[str, list[str]] = {}
    download_jobs: list[tuple[str, str, str]] = []
    for name, repo, filt, max_files, _, _ in source_specs:
        try:
            if repo not in repo_files_cache:
                repo_files_cache[repo] = sorted(api.list_repo_files(repo, repo_type="dataset"))
            matched = [f for f in repo_files_cache[repo] if filt(f)][:max_files]
            print(f"  Planned {name:10s}: {len(matched)} file(s) from {repo} -> {matched[:2]}", flush=True)
            for fn in matched:
                download_jobs.append((name, repo, fn))
        except Exception as e:
            print(f"  WARN: could not list {name} ({repo}): {e}", flush=True)

    downloaded: dict[str, list[Path]] = {s[0]: [] for s in source_specs}

    def dl_one(item):
        name, repo, fn = item
        local_p = hf_hub_download(
            repo_id=repo,
            filename=fn,
            repo_type="dataset",
            local_dir=str(raw_dir / name),
        )
        return name, Path(local_p)

    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(dl_one, j): j for j in download_jobs}
        done_cnt = 0
        for fut in as_completed(futs):
            name, repo, fn = futs[fut]
            try:
                _, p = fut.result()
                downloaded[name].append(p)
                done_cnt += 1
                mb = p.stat().st_size / (1024 * 1024)
                print(f"  [{done_cnt:2d}/{len(download_jobs)}] Ready {name}/{p.name} ({mb:.1f} MB)", flush=True)
            except Exception as e:
                print(f"  ERR downloading {name}/{fn}: {e}", flush=True)

    for k in downloaded:
        downloaded[k].sort()
    print(f"[1/3] Downloads finished in {time.perf_counter() - t0:.1f}s\n", flush=True)

    print("[2/3] Cleaning, PII-scrubbing, global xxhash64 dedup, and splitting...", flush=True)
    seen_hashes: set[int] = set()
    train_records: list[tuple[str, str, str]] = []
    val_records: list[tuple[str, str, str]] = []
    stats = {"raw": 0, "kept": 0, "dup": 0, "zh": 0, "en": 0, "mixed": 0, "val": 0}

    def ingest(raw_text: str, domain: str, allow_upsample: bool = True):
        stats["raw"] += 1
        res = clean_and_classify(raw_text)
        if res is None:
            return
        txt, lang = res
        h = xxhash.xxh64(txt.encode("utf-8")).intdigest()
        if h in seen_hashes:
            stats["dup"] += 1
            return
        seen_hashes.add(h)
        stats["kept"] += 1
        stats[lang] += 1

        if (h % 1000) < 15:
            val_records.append((txt, domain, lang))
            stats["val"] += 1
        else:
            train_records.append((txt, domain, lang))
            if allow_upsample and lang == "mixed" and args.mixed_upsample > 1:
                for _ in range(args.mixed_upsample - 1):
                    train_records.append((txt, domain, lang))

    for name, _, _, _, max_rec, proc_fn in source_specs:
        files = downloaded.get(name, [])
        if not files:
            continue
        t_src = time.perf_counter()
        before = stats["kept"]
        try:
            for txt, dom in proc_fn(files, max_rec):
                ingest(txt, dom, allow_upsample=True)
        except Exception as e:
            print(f"  WARN while reading {name}: {e}", flush=True)
        added = stats["kept"] - before
        print(
            f"  Source {name:10s}: +{added:7,} unique docs in {time.perf_counter()-t_src:5.1f}s "
            f"(cum mixed={stats['mixed']:,}, zh={stats['zh']:,}, en={stats['en']:,})",
            flush=True,
        )

    syn = generate_synthetic_ime_mixed(seed=args.seed)
    before_syn = stats["kept"]
    for txt, dom, _ in syn:
        ingest(txt, dom, allow_upsample=False)
    print(f"  Source {'synthetic':10s}: +{stats['kept'] - before_syn:7,} unique IME mixed/search docs", flush=True)

    print("\n[3/3] Shuffling and writing JSONL splits...", flush=True)
    rng = random.Random(args.seed)
    rng.shuffle(train_records)
    rng.shuffle(val_records)

    def write_jsonl(path: Path, recs: list[tuple[str, str, str]]):
        with open(path, "w", encoding="utf-8") as f:
            for txt, dom, lang in recs:
                f.write(json.dumps({"text": txt, "domain": dom, "lang": lang}, ensure_ascii=False) + "\n")

    write_jsonl(out_dir / "train.jsonl", train_records)
    write_jsonl(out_dir / "val.jsonl", val_records)
    write_jsonl(out_dir / "val_zh.jsonl", [r for r in val_records if r[2] == "zh"][:5000])
    write_jsonl(out_dir / "val_en.jsonl", [r for r in val_records if r[2] == "en"][:5000])
    write_jsonl(out_dir / "val_mixed.jsonl", [r for r in val_records if r[2] == "mixed"][:5000])
    write_jsonl(out_dir / "val_im.jsonl", [r for r in val_records if r[1] == "im"][:5000])
    write_jsonl(out_dir / "val_code.jsonl", [r for r in val_records if r[1] == "code"][:5000])

    train_chars = sum(len(r[0]) for r in train_records)
    summary = {
        "unique_clean_docs": stats["kept"],
        "duplicates_dropped": stats["dup"],
        "unique_by_lang": {"zh": stats["zh"], "en": stats["en"], "mixed": stats["mixed"]},
        "train_docs_after_upsample": len(train_records),
        "train_total_chars": train_chars,
        "val_docs": len(val_records),
        "val_by_lang": {
            "zh": sum(1 for r in val_records if r[2] == "zh"),
            "en": sum(1 for r in val_records if r[2] == "en"),
            "mixed": sum(1 for r in val_records if r[2] == "mixed"),
        },
    }
    (out_dir / "corpus_stats.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[CORPUS DONE]", json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

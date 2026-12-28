"""
V4 Real-Human Multi-Source IME Corpus Builder (100% ModelScope CDN, 30-50 MB/s, zero HF throttle!).
Supports BOTH:
  - `--scale explore` (~500M - 900M V4 tokens for fast RTX 4060 8GB exploration & distillation)
  - `--scale cloud`   (~10B - 20B V4 tokens for multi-GPU professional platform full training)

Verified ModelScope CDN Sources:
  1. `liwu/MNBVC` (`forum/`, `blog/`, `news/`) -> Authentic Chinese community chat/discussions, blogs, news
  2. `opencsg/Fineweb-Edu-Chinese-V2.1` (`4_5/`, `3_4/`) -> Top-score clean Chinese knowledge & prose
  3. `BAAI/IndustryCorpus2` (`/high/` Chinese & tech/code splits) -> Entertainment, life, finance, law, AI/code
  4. `AI-ModelScope/wikipedia-cn-20230720-filtered` -> Clean Chinese entities & proper nouns
  5. `OpenLeecher/lmsys_chat_1m_clean` (human user turns ONLY!) -> Real human CN-EN code-switching
  6. `HuggingFaceFW/fineweb-edu` -> Clean natural English & technical prose

Strict Data Hygiene:
  - AI-assistant boilerplate filter, PII scrubber (phone/ID/email/IP/URL/long digits)
  - Global xxhash64 deduplication
  - ZERO-LEAKAGE scrubbing of ALL 500 cases in `eval/bench_v4_500.json`
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
import os
from pathlib import Path
import random
import re
import subprocess
import time
import urllib.parse
import unicodedata

from modelscope.hub.api import HubApi
import pyarrow.parquet as pq
import xxhash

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
RE_AI_TONE = re.compile(
    r"^(作为一名?AI|作为一个人工智能|好的，这是一个|当然，我可以帮您|很抱歉，作为|As an AI language model|"
    r"I'm sorry, as an AI|Sure, I can help|回答下面|翻译以下句子|分类任务|给定一句话)",
    re.IGNORECASE,
)


def load_bench_scrub_regex(bench_path: str | None):
    if not bench_path or not Path(bench_path).exists():
        return None
    items = json.loads(Path(bench_path).read_text(encoding="utf-8"))
    phrases = set()
    for it in items:
        for s in (it.get("before", ""), it.get("after", ""), it.get("expected", "")):
            s = s.strip()
            if len(s) >= 6:
                phrases.add(s)
        full = (it.get("before", "") + it.get("expected", "") + it.get("after", "")).strip()
        if len(full) >= 8:
            phrases.add(full[:24])
    if not phrases:
        return None
    print(f"[CorpusV4] Loaded {len(phrases)} benchmark scrub phrases from {bench_path}", flush=True)
    return re.compile("|".join(re.escape(p) for p in phrases))


def clean_text(text: str, scrub_re=None) -> tuple[str, str] | None:
    if not text or not isinstance(text, str):
        return None
    text = unicodedata.normalize("NFC", text).strip()
    if len(text) < 6:
        return None
    if RE_AI_TONE.match(text):
        return None
    if RE_CN_PHONE.search(text) or RE_CN_ID.search(text) or RE_EMAIL.search(text) or RE_LONG_DIGITS.search(text):
        return None
    if RE_IPV4.search(text):
        return None
    if scrub_re is not None and scrub_re.search(text):
        return None

    text = RE_URL.sub("", text)
    text = RE_HTML.sub("", text)
    text = text.replace("\u3000", " ").replace("\r\n", "\n").replace("\r", "\n")
    text = RE_MULTI_SPACE.sub(" ", text)
    text = re.sub(r"\n{2,}", "\n", text).strip()

    if len(text) < 6 or len(text) > 480:
        return None
    if RE_REPEAT_CHAR.search(text):
        return None
    if text.count("|") >= 6 or text.count("\t") >= 4:
        return None
    if len(set(text)) < min(5, len(text) // 3):
        return None

    n_cjk = len(RE_CJK.findall(text))
    en_words = RE_EN_WORD.findall(text)
    n_en = sum(len(w) for w in en_words)
    n_alpha = n_cjk + n_en
    if n_alpha < 4 or (n_alpha / len(text)) < 0.38:
        return None

    if n_cjk >= 3 and len(en_words) >= 1 and n_en >= 2:
        return text, "mixed"
    if n_cjk >= 4 and n_cjk >= n_en:
        return text, "zh"
    if n_en >= 12 and n_cjk == 0:
        ascii_letters = sum(1 for c in text if "a" <= c.lower() <= "z")
        if ascii_letters / max(1, len(text)) >= 0.55:
            return text, "en"
    return None


def chunk_doc(raw: str, max_len: int = 360, max_chunks: int = 4) -> list[str]:
    raw = raw.strip()
    if len(raw) <= max_len:
        return [raw]
    paras = [p.strip() for p in re.split(r"\n+", raw) if len(p.strip()) >= 10]
    out, cur = [], ""
    for p in paras:
        if len(p) > max_len:
            for s in re.split(r"(?<=[。！？!?\.])\s*", p):
                s = s.strip()
                if not s:
                    continue
                if len(cur) + len(s) + 1 <= max_len:
                    cur = (cur + " " + s).strip() if cur and cur[-1].isascii() and s[0].isascii() else (cur + s)
                else:
                    if len(cur) >= 12:
                        out.append(cur)
                        if len(out) >= max_chunks:
                            return out
                    cur = s[:max_len]
        else:
            if len(cur) + len(p) + 1 <= max_len:
                cur = (cur + "\n" + p).strip() if cur else p
            else:
                if len(cur) >= 12:
                    out.append(cur)
                    if len(out) >= max_chunks:
                        return out
                cur = p
    if len(cur) >= 12 and len(out) < max_chunks:
        out.append(cur)
    return out


def ms_download_files(dataset_id: str, rel_paths: list[str], cache_dir: Path, max_workers: int = 2) -> list[Path]:
    """Download dataset files directly from ModelScope CDN with resume support."""
    ds_dir = cache_dir / dataset_id.replace("/", "__")
    ds_dir.mkdir(parents=True, exist_ok=True)
    out = []

    def _dl(rel: str):
        dst = ds_dir / rel
        if dst.exists() and dst.stat().st_size > 1024:
            return dst
        dst.parent.mkdir(parents=True, exist_ok=True)
        enc_rel = "/".join(urllib.parse.quote(seg) for seg in rel.split("/"))
        url = f"https://modelscope.cn/datasets/{dataset_id}/resolve/master/{enc_rel}"
        tmp = str(dst) + ".part"
        subprocess.run(["curl", "-fsSL", "-C", "-", "--retry", "4", "--retry-delay", "2", "-o", tmp, url], check=True)
        os.replace(tmp, dst)
        print(f"  [MS DL] {dataset_id}/{rel} ({dst.stat().st_size/1e6:.1f} MB)", flush=True)
        return dst

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(_dl, r) for r in rel_paths]
        for r, fut in zip(rel_paths, futs):
            try:
                out.append(fut.result())
            except Exception as e:
                print(f"  [WARN] skip {dataset_id}/{r}: {e}", flush=True)
    return out


def iter_mnbvc_gz(files: list[Path], dom: str, max_docs: int):
    n = 0
    for fp in files:
        try:
            opener = gzip.open if str(fp).endswith(".gz") else open
            with opener(fp, "rt", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    if n >= max_docs:
                        return
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except Exception:
                        continue
                    # MNBVC schemas: {"主题": ..., "回复": [{"回复": ...}]}, {"段落": [{"内容": ...}]}, {"正文": ...}, {"text": ...}
                    texts = []
                    if isinstance(obj, dict):
                        for k in ("主题", "内容", "正文", "标题", "text", "content"):
                            v = obj.get(k)
                            if isinstance(v, str) and len(v.strip()) >= 6:
                                texts.append(v.strip())
                        rep = obj.get("回复")
                        if isinstance(rep, str) and len(rep.strip()) >= 6:
                            texts.append(rep.strip())
                        elif isinstance(rep, list):
                            for r_item in rep[:16]:
                                if isinstance(r_item, dict):
                                    rv = r_item.get("回复") or r_item.get("内容") or r_item.get("text")
                                    if isinstance(rv, str) and len(rv.strip()) >= 6:
                                        texts.append(rv.strip())
                                elif isinstance(r_item, str) and len(r_item.strip()) >= 6:
                                    texts.append(r_item.strip())
                        paras = obj.get("段落")
                        if isinstance(paras, list):
                            for p in paras:
                                if isinstance(p, dict) and isinstance(p.get("内容"), str):
                                    texts.append(p["内容"].strip())
                                elif isinstance(p, str):
                                    texts.append(p.strip())
                    for raw in texts:
                        for ch in chunk_doc(raw, max_len=340, max_chunks=3):
                            yield ch, dom
                            n += 1
                            if n >= max_docs:
                                return
        except Exception as e:
            print(f"  [WARN] mnbvc read error {fp}: {e}", flush=True)


def iter_parquet_text(files: list[Path], cols: tuple[str, ...], dom: str, max_docs: int):
    n = 0
    for pf in files:
        try:
            schema_names = set(pq.read_schema(pf).names)
            col = next((c for c in cols if c in schema_names), None)
            if not col:
                continue
            tbl = pq.read_table(pf, columns=[col])
            for raw in tbl[col].to_pylist():
                if n >= max_docs:
                    return
                if not raw or not isinstance(raw, str):
                    continue
                for ch in chunk_doc(raw):
                    yield ch, dom
                    n += 1
                    if n >= max_docs:
                        return
        except Exception as e:
            print(f"  [WARN] parquet read error {pf}: {e}", flush=True)


def iter_lmsys_human(files: list[Path], max_docs: int):
    n = 0
    for pf in files:
        try:
            schema = set(pq.read_schema(pf).names)
            col = next((c for c in ("conversations", "conversation", "messages") if c in schema), None)
            if not col:
                continue
            tbl = pq.read_table(pf, columns=[col])
            for conv in tbl[col].to_pylist():
                if n >= max_docs:
                    return
                if not isinstance(conv, list):
                    continue
                for turn in conv:
                    if not isinstance(turn, dict):
                        continue
                    role = str(turn.get("role") or turn.get("from") or "").lower()
                    if role not in ("user", "human"):
                        continue
                    val = turn.get("content") or turn.get("value") or ""
                    if not val or not isinstance(val, str):
                        continue
                    for ch in chunk_doc(val, max_len=320, max_chunks=2):
                        dom = "code" if any(k in ch.lower() for k in ("python", "bug", "sql", "api", "git", "docker", "c++", "linux", "code")) else "im"
                        yield ch, dom
                        n += 1
                        if n >= max_docs:
                            return
        except Exception as e:
            print(f"  [WARN] lmsys error {pf}: {e}", flush=True)


def iter_wiki_cn(files: list[Path], max_docs: int):
    n = 0
    for jf in files:
        try:
            data = json.loads(jf.read_text(encoding="utf-8"))
            for row in data:
                if n >= max_docs:
                    return
                txt = row.get("completion", "") or row.get("text", "")
                for ch in chunk_doc(txt, max_len=340, max_chunks=3):
                    yield ch, "doc"
                    n += 1
                    if n >= max_docs:
                        return
        except Exception as e:
            print(f"  [WARN] wiki error {jf}: {e}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", choices=["explore", "medium", "cloud"], default="explore")
    ap.add_argument("--out_dir", default="artifacts/v4/corpus")
    ap.add_argument("--cache_dir", default="artifacts/ms_datasets")
    ap.add_argument("--bench", default="eval/bench_v4_500.json")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    t0 = time.perf_counter()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    scrub_re = load_bench_scrub_regex(args.bench)
    api = HubApi()

    if args.scale == "explore":
        q_mnbvc_forum = 750_000
        q_mnbvc_blog = 400_000
        q_mnbvc_news = 0
        q_fw_zh = 400_000
        q_ind_zh = 500_000
        q_ind_code = 400_000
        q_wiki = 250_000
        q_lmsys = 400_000
        q_fw_en = 450_000
        n_forum_files = 6
        n_blog_files = 4
        n_news_files = 0
        n_fw_zh_files = 20
        n_ind_files_per_cat = 1
        n_lmsys_files = 2
        n_fw_en_files = 1
    elif args.scale == "medium":
        # ~12M-14M clean docs -> ~2.3B-2.8B unique V4 tokens (1-day RTX 4060 production scale!)
        q_mnbvc_forum = 3_000_000
        q_mnbvc_blog = 1_500_000
        q_mnbvc_news = 1_500_000
        q_fw_zh = 2_000_000
        q_ind_zh = 2_400_000
        q_ind_code = 1_800_000
        q_wiki = 0
        q_lmsys = 500_000
        q_fw_en = 1_200_000
        n_forum_files = 20
        n_blog_files = 10
        n_news_files = 13
        n_fw_zh_files = 100
        n_ind_files_per_cat = 2
        n_lmsys_files = 4
        n_fw_en_files = 1
    else:
        q_mnbvc_forum = 5_000_000
        q_mnbvc_blog = 3_000_000
        q_mnbvc_news = 2_000_000
        q_fw_zh = 8_000_000
        q_ind_zh = 5_000_000
        q_ind_code = 4_000_000
        q_wiki = 1_500_000
        q_lmsys = 2_500_000
        q_fw_en = 5_000_000
        n_forum_files = 999
        n_blog_files = 999
        n_news_files = 999
        n_fw_zh_files = 100
        n_ind_files_per_cat = 12
        n_lmsys_files = 999
        n_fw_en_files = 16

    seen_hashes = set()
    train_f = open(out_dir / "train.jsonl", "w", encoding="utf-8")
    val_f = open(out_dir / "val.jsonl", "w", encoding="utf-8")
    stats = {"by_source": {}, "by_lang": {"zh": 0, "mixed": 0, "en": 0}, "by_domain": {}, "train": 0, "val": 0, "dups": 0}

    def ingest(source_name: str, iterator, mixed_upsample: int = 1):
        added = 0
        t_s = time.perf_counter()
        for raw, dom in iterator:
            res = clean_text(raw, scrub_re)
            if res is None:
                continue
            txt, lang = res
            h = xxhash.xxh64_intdigest(txt.encode("utf-8"))
            if h in seen_hashes:
                stats["dups"] += 1
                continue
            seen_hashes.add(h)
            rec = json.dumps({"text": txt, "domain": dom, "lang": lang, "source": source_name}, ensure_ascii=False) + "\n"
            if (h % 100) == 0:
                val_f.write(rec)
                stats["val"] += 1
            else:
                reps = mixed_upsample if lang == "mixed" else 1
                for _ in range(reps):
                    train_f.write(rec)
                    stats["train"] += 1
            stats["by_lang"][lang] = stats["by_lang"].get(lang, 0) + 1
            stats["by_domain"][dom] = stats["by_domain"].get(dom, 0) + 1
            added += 1
            if added % 200_000 == 0:
                print(f"  [{source_name}] +{added:,} clean docs ({time.perf_counter()-t_s:.1f}s)", flush=True)
        stats["by_source"][source_name] = added
        print(f"[DONE {source_name}] added={added:,} unique docs in {time.perf_counter()-t_s:.1f}s | total_train={stats['train']:,}", flush=True)

    # 1. MNBVC Forum + Blog + News (authentic Chinese community discussions, chat, IT blogs, news)
    print("\n--- 1. liwu/MNBVC (forum + blog + news) ---", flush=True)
    forum_fs = [f["Path"] for f in api.get_dataset_files("liwu/MNBVC", root_path="forum", recursive=True)
                if f.get("Type") == "blob" and f["Path"].endswith(".jsonl.gz")]
    blog_fs = [f["Path"] for f in api.get_dataset_files("liwu/MNBVC", root_path="blog", recursive=True)
               if f.get("Type") == "blob" and f["Path"].endswith(".jsonl.gz")]
    f_paths = ms_download_files("liwu/MNBVC", forum_fs[:n_forum_files], cache_dir, args.workers)
    ingest("mnbvc_forum", iter_mnbvc_gz(f_paths, "im", q_mnbvc_forum), mixed_upsample=2)
    b_paths = ms_download_files("liwu/MNBVC", blog_fs[:n_blog_files], cache_dir, args.workers)
    ingest("mnbvc_blog", iter_mnbvc_gz(b_paths, "im", q_mnbvc_blog), mixed_upsample=2)
    if q_mnbvc_news > 0 and n_news_files > 0:
        news_fs = [f["Path"] for f in api.get_dataset_files("liwu/MNBVC", root_path="news", recursive=True)
                   if f.get("Type") == "blob" and f["Path"].endswith(".jsonl.gz")]
        n_paths = ms_download_files("liwu/MNBVC", news_fs[:n_news_files], cache_dir, args.workers)
        ingest("mnbvc_news", iter_mnbvc_gz(n_paths, "doc", q_mnbvc_news), mixed_upsample=2)

    # 2. Fineweb-Edu-Chinese-V2.1 (4_5 top-score clean Chinese, plus 3_4 for medium/cloud!)
    print("\n--- 2. opencsg/Fineweb-Edu-Chinese-V2.1 (4_5 + 3_4) ---", flush=True)
    fwz_fs = [f["Path"] for f in api.get_dataset_files("opencsg/Fineweb-Edu-Chinese-V2.1", root_path="4_5", recursive=False)
              if f.get("Type") == "blob" and f["Path"].endswith(".parquet")][:n_fw_zh_files]
    if args.scale in ("medium", "cloud"):
        fwz_34 = [f["Path"] for f in api.get_dataset_files("opencsg/Fineweb-Edu-Chinese-V2.1", root_path="3_4", recursive=False)
                  if f.get("Type") == "blob" and f["Path"].endswith(".parquet")][:n_fw_zh_files]
        fwz_fs.extend(fwz_34)
    fwz_paths = ms_download_files("opencsg/Fineweb-Edu-Chinese-V2.1", fwz_fs, cache_dir, args.workers)
    ingest("fineweb_zh", iter_parquet_text(fwz_paths, ("text", "content"), "doc", q_fw_zh), mixed_upsample=2)

    # 3. BAAI/IndustryCorpus2 (/high/ Chinese life/entertainment/finance/law + computer/code/AI!)
    print("\n--- 3. BAAI/IndustryCorpus2 (/high/) ---", flush=True)
    zh_roots = [
        "film_entertainment/chinese/high",
        "finance_economics/chinese/high",
        "law_judiciary/chinese/high",
        "literature_emotion/chinese/high",
        "game/chinese/high",
        "accommodation_catering_hotel/chinese/high",
    ]
    code_roots = [
        "computer_communication/chinese/high",
        "computer_programming_code/chinese/high",
        "artificial_intelligence_machine_learning/chinese/high",
        "computer_programming_code/english/high",
    ]
    sel_zh, sel_code = [], []
    for r in zh_roots:
        try:
            fs = [f["Path"] for f in api.get_dataset_files("BAAI/IndustryCorpus2", root_path=r, recursive=False) if f["Path"].endswith(".parquet")]
            sel_zh.extend(fs[:n_ind_files_per_cat])
        except Exception:
            pass
    for r in code_roots:
        try:
            fs = [f["Path"] for f in api.get_dataset_files("BAAI/IndustryCorpus2", root_path=r, recursive=False) if f["Path"].endswith(".parquet")]
            sel_code.extend(fs[:n_ind_files_per_cat])
        except Exception:
            pass
    ind_zh_paths = ms_download_files("BAAI/IndustryCorpus2", sel_zh, cache_dir, args.workers)
    ingest("industry_zh", iter_parquet_text(ind_zh_paths, ("text", "content"), "doc", q_ind_zh), mixed_upsample=2)
    ind_code_paths = ms_download_files("BAAI/IndustryCorpus2", sel_code, cache_dir, args.workers)
    ingest("industry_tech", iter_parquet_text(ind_code_paths, ("text", "content"), "code", q_ind_code), mixed_upsample=2)

    # 4. Wikipedia-CN (skip when q_wiki == 0)
    if q_wiki > 0:
        print("\n--- 4. AI-ModelScope/wikipedia-cn-20230720-filtered ---", flush=True)
        wk_fs = [f["Path"] for f in api.get_dataset_files("AI-ModelScope/wikipedia-cn-20230720-filtered", recursive=False) if f["Path"].endswith(".json")]
        wk_paths = ms_download_files("AI-ModelScope/wikipedia-cn-20230720-filtered", wk_fs[:1], cache_dir, 1)
        ingest("wiki_cn", iter_wiki_cn(wk_paths, q_wiki), mixed_upsample=2)

    # 5. LMSYS-Chat-1M (REAL human user prompts ONLY -> rich CN-EN code-switching!)
    print("\n--- 5. OpenLeecher/lmsys_chat_1m_clean ---", flush=True)
    lm_fs = [f["Path"] for f in api.get_dataset_files("OpenLeecher/lmsys_chat_1m_clean", root_path="data", recursive=False) if f["Path"].endswith(".parquet")]
    lm_paths = ms_download_files("OpenLeecher/lmsys_chat_1m_clean", lm_fs[:n_lmsys_files], cache_dir, args.workers)
    ingest("lmsys_human", iter_lmsys_human(lm_paths, q_lmsys), mixed_upsample=2)

    # 6. Fineweb-Edu English
    print("\n--- 6. HuggingFaceFW/fineweb-edu ---", flush=True)
    fwe_dirs = [f["Path"] for f in api.get_dataset_files("HuggingFaceFW/fineweb-edu", root_path="data", recursive=False)]
    fwe_fs = []
    for d in fwe_dirs[:3]:
        try:
            fwe_fs.extend([f["Path"] for f in api.get_dataset_files("HuggingFaceFW/fineweb-edu", root_path=d, recursive=False) if f["Path"].endswith(".parquet")])
        except Exception:
            pass
    fwe_paths = ms_download_files("HuggingFaceFW/fineweb-edu", fwe_fs[:n_fw_en_files], cache_dir, args.workers)
    ingest("fineweb_en", iter_parquet_text(fwe_paths, ("text", "content"), "doc", q_fw_en), mixed_upsample=1)

    train_f.close()
    val_f.close()

    stats["elapsed_min"] = round((time.perf_counter() - t0) / 60.0, 2)
    (out_dir / "corpus_v4_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n=== CORPUS V4 BUILD COMPLETE in {stats['elapsed_min']} min ===", flush=True)
    print(json.dumps(stats, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()

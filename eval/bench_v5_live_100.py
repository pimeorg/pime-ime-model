"""
V5 Comprehensive 100-Case Live End-to-End C11 Streaming Benchmark:
  - 25 Mixed-Pinyin (Quanpin + mid-sentence Jianpin + partial + apostrophe)
  - 30 Typo Correction + Anti-Overcorrection (cross-swap, intra-swap, neighbor, omit, dup, nasal, valid-syl, long, EN typo)
  - 30 CN-EN Mixed Input (modern AI/dev/office/lifestyle, Pinyin-colliding EN words, CamelCase, acronyms)
  - 15 Context Homophone + Mid-Sentence Cursor FIM + Long Whole Sentence
Measures Top-1, Top-3, Top-5, False Over-Correction Rate, Cold Latency, AND Per-Keystroke Streaming P50/P95/max!
"""

import argparse
import ctypes
import json
import statistics
import time
from pathlib import Path

DOM_MAP = {"im": 6, "doc": 7, "code": 8, "search": 9}
OPT_DEFAULT = (1 << 0) | (1 << 5)


class CandV4(ctypes.Structure):
    _fields_ = [
        ("text", ctypes.c_char * 768),
        ("logp", ctypes.c_float),
        ("prob", ctypes.c_float),
        ("is_english", ctypes.c_int),
        ("n_tokens", ctypes.c_int),
        ("is_typo", ctypes.c_int),
        ("consumed_bytes", ctypes.c_int),
        ("is_lexicon", ctypes.c_int),
    ]


CASES = [
    # === 1. MIXED PINYIN (25 cases) ===
    ("mixed_py", "im", "", "", "wsyige", {"我是一个"}),
    ("mixed_py", "im", "", "", "wmmingtianjian", {"我们明天见"}),
    ("mixed_py", "im", "", "", "wmmtjian", {"我们明天见"}),
    ("mixed_py", "im", "", "", "jinttianqizhenhao", {"今天天气真好"}),
    ("mixed_py", "im", "", "", "jttqzhenhao", {"今天天气真好"}),
    ("mixed_py", "im", "", "", "xianzaishiyg", {"现在是一个"}),
    ("mixed_py", "im", "", "", "wzmganjuezhe", {"我怎么感觉这"}),
    ("mixed_py", "im", "", "", "moxingxghencha", {"模型效果很差"}),
    ("mixed_py", "im", "", "", "kanyxzhegewt", {"看一下这个问题"}),
    ("mixed_py", "im", "", "", "bzdzenmeban", {"不知道怎么办"}),
    ("mixed_py", "im", "", "", "weishenmbuxing", {"为什么不行"}),
    ("mixed_py", "im", "", "", "wsmbxing", {"为什么不行"}),
    ("mixed_py", "im", "", "", "mtshangwukaihui", {"明天上午开会"}),
    ("mixed_py", "im", "", "", "pin'y", {"拼音"}),
    ("mixed_py", "im", "", "", "zhegeyoudianmf", {"这个有点麻烦"}),
    ("mixed_py", "im", "", "", "gswomenyixia", {"告诉我们一下"}),
    ("mixed_py", "im", "", "", "nidezyzuowanlema", {"你的作业做完了吗"}),
    ("mixed_py", "im", "", "", "qishishizheyangde", {"其实是这样的"}),
    ("mixed_py", "im", "", "", "rgznfazhanhenkuai", {"人工智能发展很快"}),
    ("mixed_py", "im", "", "", "dmxshurufa", {"大模型输入法"}),
    ("mixed_py", "im", "", "", "wmjintqunali", {"我们今天去哪里"}),
    ("mixed_py", "im", "", "", "xianzzenmb", {"现在怎么办"}),
    ("mixed_py", "im", "", "", "weishenmmeiy", {"为什么没有"}),
    ("mixed_py", "im", "", "", "womendejh", {"我们的计划"}),
    ("mixed_py", "im", "", "", "qgbwkanxia", {"请帮我看下", "请给我看下", "请帮我看一下"}),

    # === 2. TYPO CORRECTION & ANTI-OVERCORRECTION (30 cases) ===
    ("typo", "im", "", "", "shemne", {"什么"}),
    ("typo", "im", "", "", "wmoen", {"我们"}),
    ("typo", "im", "", "", "yinweo", {"因为"}),
    ("typo", "im", "", "", "nihoa", {"你好"}),
    ("typo", "im", "", "", "jintain", {"今天"}),
    ("typo", "code", "这", "", "moxung", {"模型"}),
    ("typo", "im", "", "", "shnme", {"什么"}),
    ("typo", "im", "我", "", "xangqu", {"想去"}),
    ("typo", "im", "", "", "sheenme", {"什么"}),
    ("typo", "code", "这", "", "moxingg", {"模型"}),
    ("typo", "im", "明天上午", "", "kahui", {"开会"}),
    ("typo", "doc", "保护生态", "", "huajing", {"环境"}),
    ("typo", "im", "不好意思", "", "dangwu", {"耽误"}),
    ("typo", "im", "", "", "zhegewenit", {"这个问题"}),
    ("typo", "im", "", "", "buyaozheygan", {"不要这样"}),
    ("typo", "im", "", "", "womenyiqiquchfian", {"我们一起去吃饭"}),
    ("typo", "im", "", "", "weishemnebuxing", {"为什么不行"}),
    ("typo", "im", "", "", "feichnagganxie", {"非常感谢"}),
    ("typo", "im", "", "", "qingwnezhegezenmeyong", {"请问这个怎么用"}),
    ("typo", "im", "", "", "jintianxiwuquna", {"今天下午去哪"}),
    ("typo", "im", "", "", "dianano", {"电脑"}),
    ("typo", "im", "我的", "", "shoju", {"手机"}),
    ("typo", "code", "我用", "", "pyhton", {"Python", "python"}),
    ("typo", "code", "帮我", "", "deubg", {"debug"}),
    ("typo", "code", "帮我", "", "reveiw", {"review"}),
    ("typo", "code", "", "", "woyongpyhton", {"我用Python", "我用python"}),
    # Anti-overcorrection (MUST NOT over-correct!)
    ("anti_over", "code", "把模型", "到线上", "bushu", {"部署"}),
    ("anti_over", "doc", "写了一张", "启事", "xunwu", {"寻物"}),
    ("anti_over", "doc", "需要大量", "", "shijian", {"时间"}),
    ("anti_over", "doc", "双方达成", "", "gongshi", {"共识"}),

    # === 3. CN-EN MIXED INPUT (30 cases) ===
    ("cn_en", "code", "我准备", "", "woyongpython", {"我用Python", "我用python"}),
    ("cn_en", "code", "", "", "bangworeviewyixiazhegepr", {"帮我review一下这个PR"}),
    ("cn_en", "code", "", "", "chongqiyixiadockerrongqi", {"重启一下Docker容器", "重启一下docker容器"}),
    ("cn_en", "im", "", "", "zhezhoudekpizenyang", {"这周的KPI怎样"}),
    ("cn_en", "im", "", "", "maibeibinglatte", {"买杯冰latte", "买杯冰Latte"}),
    ("cn_en", "code", "", "", "yongqwenhedeepseek", {"用Qwen和DeepSeek"}),
    ("cn_en", "code", "", "", "zaiwindowsxiazhuangvscode", {"在Windows下装VSCode"}),
    ("cn_en", "im", "", "", "geiwofageemail", {"给我发个email"}),
    ("cn_en", "im", "", "", "jintianyougemeeting", {"今天有个meeting"}),
    ("cn_en", "code", "", "", "zhegebugzenmefix", {"这个bug怎么fix"}),
    ("cn_en", "code", "", "", "tijiaoyigecommit", {"提交一个commit"}),
    ("cn_en", "code", "", "", "pushdaomainfenzhi", {"push到main分支"}),
    ("cn_en", "code", "", "", "daimaoomle", {"代码OOM了"}),
    ("cn_en", "code", "", "", "zhegeapiyouwenti", {"这个API有问题"}),
    ("cn_en", "im", "", "", "bapdfzhuanchengword", {"把PDF转成Word"}),
    ("cn_en", "im", "", "", "lianjiewifi", {"连接WiFi", "连接wifi"}),
    ("cn_en", "im", "", "", "yongiphonexiazaiapp", {"用iPhone下载App", "用iPhone下载app"}),
    ("cn_en", "im", "", "", "dakaichromekanyixia", {"打开Chrome看一下"}),
    ("cn_en", "code", "", "", "zhegepromptzenmexie", {"这个prompt怎么写"}),
    ("cn_en", "code", "", "", "peizhiyixiaredishuancun", {"配置一下Redis缓存"}),
    ("cn_en", "code", "", "", "wozaiyongcursorxiedaima", {"我在用Cursor写代码"}),
    ("cn_en", "code", "", "", "debugyixiazhegeissue", {"debug一下这个issue"}),
    ("cn_en", "code", "帮我看一下这个", "", "pin'ydebug", {"拼音debug", "拼音的bug"}),
    ("cn_en", "code", "", "", "yongrsshlianshang4060", {"用rssh连上4060"}),
    ("cn_en", "code", "", "", "zhegefeaturehaimeimerge", {"这个feature还没merge"}),
    ("cn_en", "im", "", "", "geiwofayifenppt", {"给我发一份PPT"}),
    ("cn_en", "im", "", "", "womenxuyaocheckyixia", {"我们需要check一下"}),
    ("cn_en", "im", "", "", "nengbunenghelpyixia", {"能不能help一下"}),
    ("cn_en", "im", "", "", "geiwosendgefile", {"给我send个file"}),
    ("cn_en", "code", "", "", "woyaorunyixiazhegejiaoben", {"我要run一下这个脚本"}),

    # === 4. CONTEXT DISAMBIGUATION, CURSOR FIM & LONG SENTENCE (15 cases) ===
    ("ctx_fim", "doc", "数学题的", "", "gongshi", {"公式"}),
    ("ctx_fim", "doc", "这个月加班算一下", "", "gongshi", {"工时"}),
    ("ctx_fim", "doc", "小区贴出了", "期为七个工作日", "gongshi", {"公示"}),
    ("ctx_fim", "doc", "这个", "安排在明天下午三点", "huiyi", {"会议"}),
    ("ctx_fim", "im", "那段", "让我至今难忘", "huiyi", {"回忆"}),
    ("ctx_fim", "im", "有空的时候", "", "lianxi", {"联系"}),
    ("ctx_fim", "im", "不好意思让你", "", "jiudeng", {"久等"}),
    ("ctx_fim", "im", "群主把这条重要通知设为", "", "zhiding", {"置顶"}),
    ("ctx_fim", "doc", "向领导", "这个问题", "fanying", {"反映"}),
    ("ctx_fim", "doc", "化学", "非常剧烈", "fanying", {"反应"}),
    ("ctx_fim", "code", "重启一下服务器上的", "", "docker", {"Docker", "docker"}),
    ("ctx_fim", "im", "顺路去买杯冰", "", "latte", {"latte", "Latte"}),
    ("ctx_fim", "code", "用开源大模型", "", "qwen", {"Qwen", "qwen"}),
    ("ctx_fim", "code", "也可以试试蒸馏", "", "deepseek", {"DeepSeek", "deepseek"}),
    ("ctx_fim", "im", "", "", "wozenmeganjuezhemoxingxiaoguohenchane", {"我怎么感觉这模型效果很差呢"}),
]


def norm(s: str) -> str:
    return s.lower().replace(" ", "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dll", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--pdict", default=r"E:\pime\pime-win\build\dist\dicts\pinyin.pdict")
    ap.add_argument("--en_words", default=r"E:\pime\ime-model\artifacts\v4\en_words.tsv")
    ap.add_argument("--jp_phrases", default=r"E:\pime\ime-model\artifacts\v4\jianpin_phrases.tsv")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--beam", type=int, default=6)
    ap.add_argument("--temp", type=float, default=1.15)
    ap.add_argument("--stream_latency", action="store_true", help="Also benchmark per-keystroke incremental latency")
    ap.add_argument("--out_json", default="")
    args = ap.parse_args()

    dll = ctypes.CDLL(args.dll)
    dll.ime_v4_model_load_file.argtypes = [ctypes.c_char_p]
    dll.ime_v4_model_load_file.restype = ctypes.c_void_p
    dll.ime_v4_model_free.argtypes = [ctypes.c_void_p]
    dll.ime_v4_model_load_pdict.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int]
    dll.ime_v4_model_load_en_dict.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int]
    dll.ime_v4_model_load_jp_phrases.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int]
    dll.ime_v4_ctx_create.argtypes = [ctypes.c_void_p, ctypes.c_int]
    dll.ime_v4_ctx_create.restype = ctypes.c_void_p
    dll.ime_v4_ctx_free.argtypes = [ctypes.c_void_p]
    dll.ime_v4_ctx_set_options.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    dll.ime_v4_ctx_sync_prefix.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int]
    dll.ime_v4_ctx_set_fim.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int]
    dll.ime_v4_decode_stream.argtypes = [
        ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.POINTER(CandV4)
    ]
    dll.ime_v4_decode_stream.restype = ctypes.c_int

    m = dll.ime_v4_model_load_file(args.model.encode("utf-8"))
    assert m, f"Failed to load {args.model}"
    if args.pdict and Path(args.pdict).exists():
        dll.ime_v4_model_load_pdict(m, args.pdict.encode("utf-8"), 0)
    if args.en_words and Path(args.en_words).exists():
        dll.ime_v4_model_load_en_dict(m, args.en_words.encode("utf-8"), 25000)
    if args.jp_phrases and Path(args.jp_phrases).exists():
        dll.ime_v4_model_load_jp_phrases(m, args.jp_phrases.encode("utf-8"), 50000)

    ctx = dll.ime_v4_ctx_create(m, args.threads)
    dll.ime_v4_ctx_set_options(ctx, OPT_DEFAULT)
    cands = (CandV4 * 12)()

    stats = {}
    cold_lat = []
    fails = []

    for cat, dom_s, bef, aft, keys, exp_set in CASES:
        dom = DOM_MAP.get(dom_s, 6)
        if aft:
            dll.ime_v4_ctx_set_fim(ctx, bef.encode("utf-8"), aft.encode("utf-8"), dom)
        else:
            dll.ime_v4_ctx_sync_prefix(ctx, bef.encode("utf-8"), dom)
        t0 = time.perf_counter()
        n = dll.ime_v4_decode_stream(ctx, keys.encode("utf-8"), args.beam, 10, args.temp, cands)
        dt = (time.perf_counter() - t0) * 1000.0
        cold_lat.append(dt)
        got = [cands[i].text.decode("utf-8", errors="replace") for i in range(n)]
        exp_norm = {norm(e) for e in exp_set}
        h1 = bool(got) and (norm(got[0]) in exp_norm)
        h3 = any(norm(g) in exp_norm for g in got[:3])
        h5 = any(norm(g) in exp_norm for g in got[:5])
        st = stats.setdefault(cat, [0, 0, 0, 0])
        st[0] += int(h1)
        st[1] += int(h3)
        st[2] += int(h5)
        st[3] += 1
        if not h1:
            fails.append({"cat": cat, "ctx": f"{bef}|{aft}", "keys": keys, "exp": sorted(exp_set), "got": got[:4], "ms": round(dt, 1)})
            tag = "T3 " if h3 else ("T5 " if h5 else "BAD")
            print(f"[{tag}] ({cat:9s}) {keys:28s} exp={next(iter(exp_set)):14s} | got={got[:3]} ({dt:.1f}ms)", flush=True)

    # Incremental per-keystroke streaming latency benchmark across 6 realistic typing flows
    key_lats = []
    if args.stream_latency:
        flows = [
            ("", "woyongpython"),
            ("", "nidezyzuowanlema"),
            ("", "bangworeviewyixiazhegepr"),
            ("", "qingwnezhegezenmeyong"),
            ("", "chongqiyixiadockerrongqi"),
            ("", "wozenmeganjuezhemoxingxiaoguohenchane"),
        ]
        for bef, ks in flows:
            dll.ime_v4_ctx_sync_prefix(ctx, bef.encode("utf-8"), 6)
            for i in range(1, len(ks) + 1):
                t0 = time.perf_counter()
                dll.ime_v4_decode_stream(ctx, ks[:i].encode("utf-8"), args.beam, 8, args.temp, cands)
                key_lats.append((time.perf_counter() - t0) * 1000.0)

    tot1 = sum(v[0] for v in stats.values())
    tot3 = sum(v[1] for v in stats.values())
    tot5 = sum(v[2] for v in stats.values())
    totn = sum(v[3] for v in stats.values())
    print("\n================ V5 100-CASE LIVE BENCHMARK SUMMARY ================")
    for cat, (o1, o3, o5, n) in stats.items():
        print(f"  {cat:10s}: Top1={o1:2d}/{n:2d} ({100*o1/n:5.1f}%) | Top3={o3:2d}/{n:2d} ({100*o3/n:5.1f}%) | Top5={o5:2d}/{n:2d} ({100*o5/n:5.1f}%)")
    print(f"  OVERALL   : Top1={tot1}/{totn} ({100*tot1/totn:.1f}%) | Top3={tot3}/{totn} ({100*tot3/totn:.1f}%) | Top5={tot5}/{totn} ({100*tot5/totn:.1f}%)")
    cold_s = sorted(cold_lat)
    print(f"  Cold Lat  : P50={statistics.median(cold_s):.1f}ms | P95={cold_s[int(0.95*len(cold_s))]:.1f}ms | max={cold_s[-1]:.1f}ms")
    if key_lats:
        ks = sorted(key_lats)
        print(f"  Stream Key: P50={statistics.median(ks):.1f}ms | P95={ks[int(0.95*len(ks))]:.1f}ms | avg={sum(ks)/len(ks):.1f}ms | max={ks[-1]:.1f}ms ({len(ks)} keys)")

    if args.out_json:
        Path(args.out_json).write_text(json.dumps({
            "overall": {"top1": tot1, "top3": tot3, "top5": tot5, "total": totn},
            "by_cat": {k: {"top1": v[0], "top3": v[1], "top5": v[2], "n": v[3]} for k, v in stats.items()},
            "cold_p50_ms": round(statistics.median(cold_s), 2),
            "cold_p95_ms": round(cold_s[int(0.95 * len(cold_s))], 2),
            "stream_p50_ms": round(statistics.median(key_lats), 2) if key_lats else None,
            "stream_p95_ms": round(sorted(key_lats)[int(0.95 * len(key_lats))], 2) if key_lats else None,
            "fails": fails,
        }, ensure_ascii=False, indent=2), encoding="utf-8")

    dll.ime_v4_ctx_free(ctx)
    dll.ime_v4_model_free(m)


if __name__ == "__main__":
    main()

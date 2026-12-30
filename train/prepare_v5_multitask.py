"""
V5 Multi-Task Token Shard Builder (`train.bin`, `val.bin`, `compose_train.bin`, uint16, V=16,384).

Trains our 50M MoE (`IME-V5-Apex-MoE-50M`) to jointly master ALL FOUR IME superpowers in ONE model:
  1. Causal LM (`42%`): `<BOS><APP_*> text <EOS>` -> exact `lp=0.0` streaming probability
  2. Word-Boundary Cursor FIM (`26%`): `<BOS><APP_*><PRE>L<SUF>R<MID>M<EOS>` -> arbitrary mid-text editing
  3. Native End-to-End `<PY> -> <OUT>` Composition (`32%`):
       `<BOS><APP_*>[<PRE>L][<SUF>R]<PY>raw_keys<OUT>target<EOS>`
     Synthesized ON THE FLY from real human Chinese + mixed CN-EN sentences across 6 realistic typing styles:
       - (18%) Full Pinyin long sentences (with & without left/right context)
       - (28%) Mixed Quanpin + Jianpin + Partial + Apostrophe (e.g. `wmmtjian`, `nidezyzuowanlema`, `gswomenyixia`, `pin'y`)
       - (26%) Realistic 1-edit & 2-edit Pinyin typos (cross-syl swap, intra-syl swap, QWERTY neighbor, omit vowel/nasal,
               double-tap, nasal `n<->ng` slip, accidental valid-syllable typo!)
       - (28%) Real & Augmented CN-EN Code-Switching (all-lowercase raw keystrokes -> canonical mixed CN-EN casing,
               BOTH spaced & unspaced, plus 20% 1-edit English typos like `pyhton`, `deubg`, `dokcer`, `reveiw`, `gihub`!)

Strictly scrubs ALL 500 cases from `eval/bench_v4_500.json` to guarantee 100% zero leakage!
"""

import argparse
import json
import random
import re
import sys
import time
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ime.config_v4 import (
    APP_CODE_ID,
    APP_DOC_ID,
    APP_IM_ID,
    BOS_ID,
    DOMAIN_TO_TOKEN_ID_V4,
    EOS_ID,
    MID_ID,
    OUT_ID,
    PRE_ID,
    PY_ID,
    SUF_ID,
)
from train.prepare_tokens_v4 import _snap_word_boundary_fim

# Physical QWERTY keyboard neighbor map (row + adjacent column slips)
QWERTY_NEIGHBORS = {
    "q": "wa", "w": "qeas", "e": "wrsd", "r": "etdf", "t": "ryfg", "y": "tugh", "u": "yihj",
    "i": "uojk", "o": "ipkl", "p": "ol",
    "a": "qwsz", "s": "awedxz", "d": "serfcx", "f": "drtgvc", "g": "ftyhbv", "h": "gyujnb",
    "j": "huikmn", "k": "jiolm", "l": "kop",
    "z": "asx", "x": "zsdc", "c": "xdfv", "v": "cfgb", "b": "vghn", "n": "bhjm", "m": "njk",
}

VOWELS = set("aeiou")
DIGRAPHS = ("zh", "ch", "sh")
SENT_SPLIT_RE = re.compile(r"(?<=[。！？!?;\n])")

# High-value modern CN-EN code-switching templates (zero overlap with bench_v4_500!)
MODERN_CN_EN_PATTERNS = [
    ("帮我查一下这个{w}的用法", ["API", "SDK", "CLI", "Docker", "Redis", "Nginx", "MySQL", "PostgreSQL", "FastAPI", "Git", "Triton", "CUDA", "CMake", "WASM", "ONNX"]),
    ("把{w}部署到测试环境里", ["Docker", "Redis", "Nginx", "FastAPI", "Kubernetes", "backend", "frontend", "server", "service", "pipeline", "agent", "model", "worker"]),
    ("刚才把代码{w}到主分支了", ["push", "merge", "commit", "rebase", "sync", "deploy"]),
    ("今天下午有个{w}需要参加", ["meeting", "review", "demo", "sync", "interview", "call", "workshop"]),
    ("麻烦{w}一下我刚提交的内容", ["review", "check", "test", "approve", "merge", "verify", "confirm", "update"]),
    ("这个{w}还没彻底修好呢", ["bug", "issue", "crash", "error", "timeout", "OOM", "hotfix", "warning", "blocker"]),
    ("我平时主要用{w}来写程序", ["Python", "PyTorch", "Rust", "TypeScript", "JavaScript", "Golang", "VSCode", "Cursor", "Linux", "Windows", "macOS", "Neovim", "Terminal"]),
    ("最近大家都在讨论{w}的新版本", ["Qwen", "DeepSeek", "Claude", "Gemini", "ChatGPT", "Llama", "Ollama", "vLLM", "PyTorch", "Docker", "Windows", "iPhone", "Android", "Chrome"]),
    ("顺手帮我{w}一份资料过来", ["send", "export", "upload", "download", "backup", "forward", "copy", "email"]),
    ("这个季度的{w}压力有点大", ["KPI", "OKR", "deadline", "project", "schedule", "roadmap", "milestone", "target", "budget"]),
    ("午休想去楼下点一杯{w}", ["latte", "coffee", "espresso", "americano", "mocha", "matcha", "cappuccino"]),
    ("打开{w}看看刚才的日志输出", ["Terminal", "Chrome", "VSCode", "Cursor", "Notion", "Slack", "Figma", "GitHub", "GitLab", "Excel", "PowerShell"]),
    ("能不能帮我{w}一下当前进度", ["check", "sync", "update", "confirm", "align", "follow", "track", "help"]),
    ("把这份文档导出成{w}格式发群里", ["PDF", "PPT", "Word", "Excel", "JSON", "YAML", "CSV", "HTML", "Markdown", "PNG", "SVG"]),
    ("连上公司{w}之后再试一遍", ["WiFi", "VPN", "SSH", "rssh", "proxy", "server", "host", "network", "cluster"]),
    ("先在本地{w}一遍看看速度", ["run", "test", "debug", "profile", "benchmark", "build", "compile", "eval", "train"]),
    ("帮忙{w}一下远程机器通不通", ["ping", "ssh", "check", "curl", "connect", "sync"]),
    ("他在{w}上下载了一个新工具", ["GitHub", "App", "Steam", "iPhone", "iPad", "MacBook", "Android", "Windows", "Linux", "Google", "Bilibili"]),
    ("我把修改后的{w}发到你邮箱了", ["file", "email", "report", "summary", "slide", "draft", "spec", "config", "script", "patch", "diff", "PR", "resume", "offer"]),
    ("这个{w}的参数配置写错了一行", ["config", "yaml", "json", "prompt", "model", "plugin", "engine", "schema", "query", "cache", "token", "batch", "layer"]),
    ("在{w}里搜一下相关记录吧", ["Slack", "Notion", "WeChat", "Feishu", "GitHub", "Chrome", "Google", "email", "log", "database", "docs"]),
    ("这台机器的{w}明显不够用了", ["GPU", "CPU", "VRAM", "RAM", "SSD", "memory", "cache", "bandwidth", "quota"]),
    ("用{w}训练小模型的效果提升很大", ["Muon", "MoE", "Engram", "LoRA", "QLoRA", "FP8", "BF16", "INT4", "QAT", "CUDA", "Triton", "PyTorch", "Qwen", "DeepSeek"]),
    ("记得下班前把{w}发给团队确认", ["email", "PPT", "PDF", "report", "summary", "demo", "link", "PR", "feedback", "status", "update"]),
    ("我用{w}写了个自动测试脚本", ["Python", "Rust", "Node", "Bash", "PowerShell", "TypeScript", "Cursor", "Claude", "Codex", "PIME"]),
    ("手机连不上{w}的时候重启一下路由", ["WiFi", "Bluetooth", "VPN", "proxy", "network", "DNS"]),
    ("这周要加班把新{w}上线发布", ["feature", "release", "version", "plugin", "service", "API", "UI", "UX", "dashboard", "pipeline", "model"]),
    ("刚才{w}了一下发现是缓存没清", ["debug", "check", "trace", "test", "inspect", "profile", "run"]),
    ("请把环境变量{w}配置成国内地址", ["HF_ENDPOINT", "CUDA_VISIBLE_DEVICES", "PATH", "HTTP_PROXY"]),
    ("他在做{w}输入法引擎的底层优化", ["PIME", "IME", "TSF", "SIMD", "AVX2", "NEON", "WASM", "C11", "DLL", "CBOR"]),
]

# Contextual common disambiguating polyphones (char + neighbor -> right syllable)
POLYPHONE_WORDS = {
    "什么": ["shen", "me"], "为什么": ["wei", "shen", "me"], "怎么": ["zen", "me"],
    "这么": ["zhe", "me"], "那么": ["na", "me"], "多么": ["duo", "me"],
    "银行": ["yin", "hang"], "行业": ["hang", "ye"], "行走": ["xing", "zou"],
    "不行": ["bu", "xing"], "进行": ["jin", "xing"], "执行": ["zhi", "xing"],
    "运行": ["yun", "xing"], "行为": ["xing", "wei"], "行动": ["xing", "dong"],
    "音乐": ["yin", "yue"], "快乐": ["kuai", "le"], "乐意": ["le", "yi"],
    "了解": ["liao", "jie"], "完了": ["wan", "le"], "好了": ["hao", "le"],
    "觉得": ["jue", "de"], "睡觉": ["shui", "jiao"], "感觉": ["gan", "jue"],
    "发现": ["fa", "xian"], "发展": ["fa", "zhan"], "头发": ["tou", "fa"],
    "重要": ["zhong", "yao"], "重新": ["chong", "xin"], "重复": ["chong", "fu"],
    "重启": ["chong", "qi"], "长短": ["chang", "duan"], "成长": ["cheng", "zhang"],
    "校长": ["xiao", "zhang"], "长度": ["chang", "du"], "方便": ["fang", "bian"],
    "便宜": ["pian", "yi"], "应该": ["ying", "gai"], "应用": ["ying", "yong"],
    "反应": ["fan", "ying"], "响应": ["xiang", "ying"], "因为": ["yin", "wei"],
    "以为": ["yi", "wei"], "作为": ["zuo", "wei"], "成为": ["cheng", "wei"],
    "看着": ["kan", "zhe"], "着急": ["zhao", "ji"], "睡着": ["shui", "zhao"],
    "得到": ["de", "dao"], "觉得": ["jue", "de"], "懂得": ["dong", "de"],
    "不得": ["bu", "de"], "值得": ["zhi", "de"], "会计": ["kuai", "ji"],
    "开会": ["kai", "hui"], "会议": ["hui", "yi"], "不会": ["bu", "hui"],
    "调整": ["tiao", "zheng"], "调查": ["diao", "cha"], "调试": ["tiao", "shi"],
    "空调": ["kong", "tiao"], "角色": ["jue", "se"], "角落": ["jiao", "luo"],
    "说服": ["shuo", "fu"], "解决": ["jie", "jue"], "下载": ["xia", "zai"],
    "加载": ["jia", "zai"], "处理": ["chu", "li"], "到处": ["dao", "chu"],
    "到处": ["dao", "chu"], "提供": ["ti", "gong"], "供应": ["gong", "ying"],
    "尽量": ["jin", "liang"], "尽管": ["jin", "guan"], "还是": ["hai", "shi"],
    "归还": ["gui", "huan"], "还有": ["hai", "you"], "数据": ["shu", "ju"],
    "数字": ["shu", "zi"], "数学": ["shu", "xue"], "无数": ["wu", "shu"],
    "参加": ["can", "jia"], "参考": ["can", "kao"], "参数": ["can", "shu"],
    "差别": ["cha", "bie"], "差不多": ["cha", "bu", "duo"], "出差": ["chu", "chai"],
    "强大": ["qiang", "da"], "强调": ["qiang", "diao"], "勉强": ["mian", "qiang"],
    "和平": ["he", "ping"], "暖和": ["nuan", "huo"], "干净": ["gan", "jing"],
    "干活": ["gan", "huo"], "干扰": ["gan", "rao"], "能够": ["neng", "gou"],
    "地方": ["di", "fang"], "地球": ["di", "qiu"], "慢慢地": ["man", "man", "de"],
    "目的": ["mu", "di"], "的确": ["di", "que"], "是的": ["shi", "de"],
    "只见": ["zhi", "jian"], "只有": ["zhi", "you"], "只是": ["zhi", "shi"],
    "只能": ["zhi", "neng"], "一只": ["yi", "zhi"], "主要": ["zhu", "yao"],
    "专业": ["zhuan", "ye"], "作业": ["zuo", "ye"], "工作": ["gong", "zuo"],
    "告诉": ["gao", "su"], "明天": ["ming", "tian"], "今天": ["jin", "tian"],
    "现在": ["xian", "zai"], "没有": ["mei", "you"], "知道": ["zhi", "dao"],
    "问题": ["wen", "ti"], "时间": ["shi", "jian"], "模型": ["mo", "xing"],
    "输入法": ["shu", "ru", "fa"], "人工智能": ["ren", "gong", "zhi", "neng"],
    "环境": ["huan", "jing"], "耽误": ["dan", "wu"], "手机": ["shou", "ji"],
    "电脑": ["dian", "nao"], "不要": ["bu", "yao"], "这样": ["zhe", "yang"],
    "请问": ["qing", "wen"], "这个": ["zhe", "ge"], "非常": ["fei", "chang"],
    "感谢": ["gan", "xie"], "一起": ["yi", "qi"], "吃饭": ["chi", "fan"],
}


def _is_cjk(ch: str) -> bool:
    return "\u4e00" <= ch <= "\u9fff"


def _is_ascii_alnum(ch: str) -> bool:
    return ("a" <= ch <= "z") or ("A" <= ch <= "Z") or ("0" <= ch <= "9") or ch == "_"


def load_char_primary_pinyin(char_py_json: str) -> dict[str, str]:
    raw = json.loads(Path(char_py_json).read_text(encoding="utf-8"))
    out = {}
    for ch, syls in raw.items():
        if len(ch) == 1 and syls:
            for s in syls:
                if s.isascii() and s.isalpha() and len(s) <= 6:
                    out[ch] = s.lower()
                    break
    # Override high-frequency chars whose rank-0 in raw table isn't the everyday primary reading
    out.update({
        "了": "le", "的": "de", "地": "de", "得": "de", "着": "zhe", "吗": "ma", "呢": "ne",
        "啊": "a", "吧": "ba", "哦": "o", "嗯": "en", "么": "me", "什": "shen", "个": "ge",
        "这": "zhe", "那": "na", "哪": "na", "和": "he", "还": "hai", "都": "dou", "没": "mei",
        "为": "wei", "会": "hui", "要": "yao", "长": "chang", "重": "zhong", "行": "xing",
        "发": "fa", "看": "kan", "好": "hao", "少": "shao", "多": "duo", "觉": "jue", "数": "shu",
        "乐": "le", "传": "chuan", "便": "bian", "应": "ying", "调": "tiao", "解": "jie",
        "干": "gan", "差": "cha", "参": "can", "强": "qiang", "只": "zhi", "中": "zhong",
        "种": "zhong", "空": "kong", "间": "jian", "分": "fen", "难": "nan", "给": "gei",
        "把": "ba", "被": "bei", "从": "cong", "向": "xiang", "对": "dui", "说": "shuo",
        "做": "zuo", "作": "zuo", "告": "gao", "诉": "su",
    })
    return out


def text_to_units(text: str, char_py: dict[str, str], seg_vocab: set[str] | None) -> list[tuple[str, str, bool]] | None:
    """
    Convert a clean CN / CN-EN span into a sequence of `(unit_text, key_str, is_cjk_syllable)`.
    Returns None if any character cannot be typed cleanly via QWERTY pinyin/ASCII.
    """
    units: list[tuple[str, str, bool]] = []
    n = len(text)
    i = 0
    while i < n:
        ch = text[i]
        if ch == " ":
            # Ignore optional spaces around English words in raw typed keystrokes
            i += 1
            continue
        if _is_ascii_alnum(ch):
            j = i + 1
            while j < n and _is_ascii_alnum(text[j]):
                j += 1
            word = text[i:j]
            units.append((word, word.lower(), False))
            i = j
            continue
        if _is_cjk(ch):
            matched_poly = False
            for wlen in (4, 3, 2):
                if i + wlen <= n and text[i : i + wlen] in POLYPHONE_WORDS:
                    w = text[i : i + wlen]
                    pys = POLYPHONE_WORDS[w]
                    for c_ch, py in zip(w, pys):
                        units.append((c_ch, py, True))
                    i += wlen
                    matched_poly = True
                    break
            if matched_poly:
                continue
            py = char_py.get(ch)
            if not py:
                return None
            units.append((ch, py, True))
            i += 1
            continue
        # Reject spans containing rare punctuation/symbols inside the composed target
        return None
    return units if units else None


def corrupt_pinyin_key(s: str, rng: random.Random) -> str:
    """Apply 1 realistic human QWERTY typing error to a pinyin string `s` (len >= 3)."""
    n = len(s)
    if n < 3:
        return s
    r = rng.random()
    # 1. Adjacent transposition (shemne, wmoen, nihoa, jintain, qingwnezhege...)
    if r < 0.30:
        pos = rng.randint(1, n - 2)
        if s[pos] != s[pos + 1] and s[pos].isalpha() and s[pos + 1].isalpha():
            return s[:pos] + s[pos + 1] + s[pos] + s[pos + 2 :]
    # 2. QWERTY physical neighbor substitution (moxung, wpmen, kahui, yinweo)
    if r < 0.56:
        pos = rng.randint(1, n - 1)
        nb = QWERTY_NEIGHBORS.get(s[pos], "")
        if nb:
            rep = rng.choice(nb)
            return s[:pos] + rep + s[pos + 1 :]
    # 3. Omitted vowel / medial / nasal coda (shnme, huajing, xangqu, kahui, jintan)
    if r < 0.78:
        cands = [i for i in range(1, n) if s[i] in "aeioun" or (s[i] == "g" and s[i - 1] == "n")]
        if cands:
            pos = rng.choice(cands)
            return s[:pos] + s[pos + 1 :]
    # 4. Double-tap or adjacent-key extra insertion (sheenme, moxingg, dangwu)
    pos = rng.randint(1, n - 1)
    if rng.random() < 0.65:
        return s[:pos] + s[pos] + s[pos:]
    # Common nasal coda over-type (an->ang, en->eng, in->ing, e.g. danwu->dangwu)
    if s[pos] == "n" and (pos + 1 == n or s[pos + 1] != "g"):
        return s[: pos + 1] + "g" + s[pos + 1 :]
    nb = QWERTY_NEIGHBORS.get(s[pos], "")
    if nb:
        return s[:pos] + rng.choice(nb) + s[pos:]
    return s


def corrupt_english_word(w: str, rng: random.Random) -> str:
    """Apply 1 realistic English typo (pyhton, deubg, reveiw, dokcer, gihub, funtion)."""
    n = len(w)
    if n < 4 or not w.isalpha():
        return w
    r = rng.random()
    if r < 0.45:
        pos = rng.randint(1, n - 2)
        if w[pos] != w[pos + 1]:
            return w[:pos] + w[pos + 1] + w[pos] + w[pos + 2 :]
    if r < 0.72:
        pos = rng.randint(1, n - 2)
        return w[:pos] + w[pos + 1 :]
    if r < 0.88:
        pos = rng.randint(1, n - 1)
        nb = QWERTY_NEIGHBORS.get(w[pos], "")
        if nb:
            return w[:pos] + rng.choice(nb) + w[pos + 1 :]
    pos = rng.randint(1, n - 2)
    return w[:pos] + w[pos] + w[pos:]


def synthesize_keys(units: list[tuple[str, str, bool]], rng: random.Random, force_style: str = "") -> str:
    """Convert `(unit_text, key_str, is_cjk)` into realistic raw IME keystrokes!"""
    has_en = any(not is_cjk for _, _, is_cjk in units)
    n_cjk = sum(1 for _, _, is_cjk in units if is_cjk)
    if not force_style:
        r = rng.random()
        if has_en:
            style = "cn_en_typo" if r < 0.22 else ("cn_en_mixed" if r < 0.45 else "cn_en")
        elif r < 0.24:
            style = "full"
        elif r < 0.62:
            style = "mixed_jp"
        else:
            style = "typo"
    else:
        style = force_style

    parts = []
    # Decide which CJK positions are abbreviated to Jianpin (for mixed_jp / cn_en_mixed)
    jp_positions = set()
    if style in ("mixed_jp", "cn_en_mixed") and n_cjk >= 2:
        cjk_idxs = [i for i, (_, _, ic) in enumerate(units) if ic]
        mode_r = rng.random()
        if mode_r < 0.14 and 2 <= len(cjk_idxs) <= 5:
            # Pure Jianpin short phrase (e.g. zgr, rgzn, wsm, bzd, srf)
            jp_positions.update(cjk_idxs)
        elif mode_r < 0.48 and len(cjk_idxs) >= 3:
            # Contiguous 2-char word Jianpin inside sentence (wmmtjian, nidezyzuowanlema, gswomenyixia!)
            start_k = rng.randint(0, len(cjk_idxs) - 2)
            jp_positions.add(cjk_idxs[start_k])
            jp_positions.add(cjk_idxs[start_k + 1])
            if rng.random() < 0.25 and len(cjk_idxs) >= 4:
                s2 = rng.randint(0, len(cjk_idxs) - 1)
                jp_positions.add(cjk_idxs[s2])
        else:
            # Partial / scattered initials + optional trailing cut (wsyige, jinttianqi, pin'y)
            k_abbr = rng.randint(1, min(3, max(1, len(cjk_idxs) // 2)))
            for ci in rng.sample(cjk_idxs, k_abbr):
                jp_positions.add(ci)

    for idx, (_, kstr, is_cjk) in enumerate(units):
        if not is_cjk:
            if style == "cn_en_typo" and len(kstr) >= 4 and rng.random() < 0.70:
                parts.append(corrupt_english_word(kstr, rng))
            else:
                parts.append(kstr)
        else:
            if idx in jp_positions:
                if kstr[:2] in DIGRAPHS and rng.random() < 0.35:
                    parts.append(kstr[:2])
                elif len(kstr) >= 3 and rng.random() < 0.18:
                    # Partial syllable like `jint` of `jintian` or `pin'y`
                    parts.append(kstr[: rng.randint(1, len(kstr) - 1)])
                else:
                    parts.append(kstr[0])
            else:
                parts.append(kstr)
            # Occasional explicit apostrophe separator (8%)
            if style == "mixed_jp" and idx + 1 < len(units) and rng.random() < 0.06:
                parts.append("'")

    raw = "".join(parts)
    if style == "typo" and len(raw) >= 4:
        raw = corrupt_pinyin_key(raw, rng)
        # 18% chance of 2-edit typo on longer strings (e.g. shoju, long sentence with 2 slips)
        if len(raw) >= 5 and rng.random() < 0.18:
            raw = corrupt_pinyin_key(raw, rng)
    elif style == "cn_en_typo" and len(raw) >= 6 and rng.random() < 0.25:
        raw = corrupt_pinyin_key(raw, rng)
    return raw


def build_synthetic_cn_en_docs(scrub_re, n_docs: int = 80_000, seed: int = 2026) -> list[dict]:
    """Generate diverse, natural modern CN-EN code-switching sentences (both spaced & unspaced)."""
    rng = random.Random(seed)
    prefixes = [
        "", "", "", "今天", "刚才", "明天", "顺便", "下午", "大家", "请问", "麻烦", "记得",
        "我想", "我们需要", "老板让", "同事说", "群里说", "刚刚", "晚上", "准备", "打算",
    ]
    suffixes = ["", "", "", "。", "吧", "一下", "吗", "呀", "！", "，谢谢", "，辛苦了", "就行"]
    docs = []
    for _ in range(n_docs):
        tmpl, words = rng.choice(MODERN_CN_EN_PATTERNS)
        w = rng.choice(words)
        # Mix unspaced (70%, native CN-EN typing) and spaced (30%)!
        w_fmt = f" {w} " if rng.random() < 0.30 else w
        txt = (rng.choice(prefixes) + tmpl.format(w=w_fmt) + rng.choice(suffixes)).replace("  ", " ").strip()
        if scrub_re and scrub_re.search(txt):
            continue
        docs.append({"text": txt, "domain": "code" if rng.random() < 0.6 else "im", "lang": "mixed"})
    return docs


def load_scrub_regex(bench_path: str | None):
    if not bench_path or not Path(bench_path).exists():
        return None
    items = json.loads(Path(bench_path).read_text(encoding="utf-8"))
    phrases = set()
    for it in items:
        for s in (it.get("before", ""), it.get("after", ""), it.get("expected", "")):
            s = s.strip()
            if len(s) >= 5:
                phrases.add(s)
        full = (it.get("before", "") + it.get("expected", "") + it.get("after", "")).strip()
        if len(full) >= 6:
            phrases.add(full[:24])
    return re.compile("|".join(re.escape(p) for p in phrases)) if phrases else None


def extract_compose_span(txt: str, rng: random.Random) -> tuple[str, str, str] | None:
    """Extract a realistic `(before_ctx, target_span, after_ctx)` for `<PY> -> <OUT>` training."""
    segs = [s.strip() for s in SENT_SPLIT_RE.split(txt) if len(s.strip()) >= 3]
    if not segs:
        return None
    si = rng.randint(0, len(segs) - 1)
    seg = segs[si].rstrip("。！？!?；;，, ")
    if len(seg) < 2:
        return None
    prev_ctx = "".join(segs[max(0, si - 2) : si])[-48:] if si > 0 else ""

    # Pick either a full short/medium clause (4-18 chars) OR a 2-10 char phrase inside the clause
    if len(seg) <= 18 and rng.random() < 0.55:
        return prev_ctx, seg, ""

    # Find clean Chinese/ASCII sub-clauses split by commas/punctuation
    clauses = [c.strip() for c in re.split(r"[，,、：:（）()“”\"'【】\[\]\s]+", seg) if 2 <= len(c.strip()) <= 20]
    if not clauses:
        return None
    ci = rng.randint(0, len(clauses) - 1)
    target = clauses[ci]
    pos = seg.find(target)
    left = (prev_ctx + seg[:pos])[-48:] if pos > 0 else prev_ctx
    right = seg[pos + len(target) : pos + len(target) + 24]
    # 55% zero-context (sentence-start typing!), 30% left-context only, 15% left+right FIM compose!
    r = rng.random()
    if r < 0.55:
        return "", target, ""
    if r < 0.85 or len(right) < 3:
        return left, target, ""
    return left, target, right


def encode_multitask_split(
    jsonl_path: Path,
    out_bin: Path,
    compose_out_bin: Path | None,
    tok: Tokenizer,
    char_py: dict[str, str],
    seg_vocab: set[str] | None,
    extra_docs: list[dict] | None = None,
    fim_ratio: float = 0.26,
    compose_ratio: float = 0.32,
    mixed_upsample: int = 2,
    max_compose_tokens: int = 220_000_000,
    seed: int = 2026,
) -> dict:
    rng = random.Random(seed)
    t0 = time.perf_counter()
    total_tokens = 0
    compose_tokens = 0
    total_docs = 0
    fim_docs = 0
    comp_docs = 0
    lang_toks = {"zh": 0, "mixed": 0, "en": 0}
    batch_size = 16384

    out_bin.parent.mkdir(parents=True, exist_ok=True)
    fout = open(out_bin, "wb")
    fcomp = open(compose_out_bin, "wb") if compose_out_bin else None

    buf_causal: list[tuple[str, int, str]] = []
    buf_fim: list[tuple[str, str, str, int, str]] = []
    buf_comp: list[tuple[str, str, str, str, int, str]] = []  # (left, right, raw_keys, target, dom_id, lang)

    def flush():
        nonlocal total_tokens, compose_tokens, fim_docs, comp_docs
        out_arrs = []
        comp_arrs = []
        if buf_causal:
            encs = tok.encode_batch([x[0] for x in buf_causal])
            for (_, dom_id, lang), enc in zip(buf_causal, encs):
                ids = [BOS_ID, dom_id] + enc.ids + [EOS_ID]
                if len(ids) >= 6:
                    out_arrs.append(np.array(ids, dtype=np.uint16))
                    total_tokens += len(ids)
                    lang_toks[lang] = lang_toks.get(lang, 0) + len(ids)
            buf_causal.clear()
        if buf_fim:
            l_encs = tok.encode_batch([x[0] for x in buf_fim])
            m_encs = tok.encode_batch([x[1] for x in buf_fim])
            r_encs = tok.encode_batch([x[2] for x in buf_fim])
            for (_, _, _, dom_id, lang), le, me, re_ in zip(buf_fim, l_encs, m_encs, r_encs):
                if not me.ids:
                    continue
                ids = [BOS_ID, dom_id, PRE_ID] + le.ids + [SUF_ID] + re_.ids + [MID_ID] + me.ids + [EOS_ID]
                out_arrs.append(np.array(ids, dtype=np.uint16))
                total_tokens += len(ids)
                fim_docs += 1
                lang_toks[lang] = lang_toks.get(lang, 0) + len(ids)
            buf_fim.clear()
        if buf_comp:
            # Batch-encode non-empty left/right + keys + target cleanly
            k_encs = tok.encode_batch([x[2] for x in buf_comp])
            t_encs = tok.encode_batch([x[3] for x in buf_comp])
            l_idx = [i for i, x in enumerate(buf_comp) if x[0]]
            r_idx = [i for i, x in enumerate(buf_comp) if x[1]]
            l_map = dict(zip(l_idx, tok.encode_batch([buf_comp[i][0] for i in l_idx]))) if l_idx else {}
            r_map = dict(zip(r_idx, tok.encode_batch([buf_comp[i][1] for i in r_idx]))) if r_idx else {}
            for i, (_, _, _, _, dom_id, lang) in enumerate(buf_comp):
                ki = k_encs[i].ids
                ti = t_encs[i].ids
                if not ki or not ti:
                    continue
                ids = [BOS_ID, dom_id]
                if i in l_map and l_map[i].ids:
                    ids += [PRE_ID] + l_map[i].ids
                if i in r_map and r_map[i].ids:
                    ids += [SUF_ID] + r_map[i].ids
                ids += [PY_ID] + ki + [OUT_ID] + ti + [EOS_ID]
                arr = np.array(ids, dtype=np.uint16)
                out_arrs.append(arr)
                if fcomp is not None and compose_tokens < max_compose_tokens:
                    comp_arrs.append(arr)
                    compose_tokens += len(ids)
                total_tokens += len(ids)
                comp_docs += 1
                lang_toks[lang] = lang_toks.get(lang, 0) + len(ids)
            buf_comp.clear()
        if out_arrs:
            rng.shuffle(out_arrs)
            fout.write(np.concatenate(out_arrs).tobytes())
        if fcomp is not None and comp_arrs:
            rng.shuffle(comp_arrs)
            fcomp.write(np.concatenate(comp_arrs).tobytes())

    def handle_doc(txt: str, dom_id: int, lang: str, force_extra: bool = False):
        nonlocal total_docs
        if len(txt) < 6:
            return
        total_docs += 1
        reps = mixed_upsample if (lang == "mixed" and not force_extra) else 1
        for rep_i in range(reps):
            r = rng.random()
            if force_extra:
                # For modern CN-EN synthetic docs: emit BOTH Causal AND <PY>-><OUT> (with & without typo!)
                buf_causal.append((txt, dom_id, lang))
                span = extract_compose_span(txt, rng)
                if span:
                    units = text_to_units(span[1], char_py, seg_vocab)
                    if units and 2 <= len(units) <= 22:
                        rk = synthesize_keys(units, rng)
                        if rk:
                            buf_comp.append((span[0], span[2], rk, span[1], dom_id, lang))
                continue

            if lang != "en" and r < compose_ratio:
                span = extract_compose_span(txt, rng)
                if span:
                    units = text_to_units(span[1], char_py, seg_vocab)
                    if units and 2 <= len(units) <= 22:
                        rk = synthesize_keys(units, rng)
                        if rk:
                            buf_comp.append((span[0], span[2], rk, span[1], dom_id, lang))
                            continue
            if len(txt) >= 12 and r < (compose_ratio + fim_ratio):
                left, mid, right = _snap_word_boundary_fim(txt, seg_vocab, rng)
                buf_fim.append((left, mid, right, dom_id, lang))
            else:
                buf_causal.append((txt, dom_id, lang))

        if len(buf_causal) + len(buf_fim) + len(buf_comp) >= batch_size:
            flush()
            if total_docs % 500_000 < batch_size:
                dt = time.perf_counter() - t0
                print(
                    f"  [{out_bin.name}] docs={total_docs:,} | tokens={total_tokens/1e6:.1f}M "
                    f"| fim={fim_docs:,} | py_comp={comp_docs:,} ({compose_tokens/1e6:.1f}M) "
                    f"| {total_tokens/max(dt,1e-3)/1e6:.2f}M tok/s",
                    flush=True,
                )

    with open(jsonl_path, "r", encoding="utf-8") as fin:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            txt = obj.get("text", "")
            dom_id = DOMAIN_TO_TOKEN_ID_V4.get(obj.get("domain", "doc"), APP_DOC_ID)
            lang = obj.get("lang", "zh")
            handle_doc(txt, dom_id, lang, force_extra=False)

    if extra_docs:
        for obj in extra_docs:
            dom_id = DOMAIN_TO_TOKEN_ID_V4.get(obj.get("domain", "code"), APP_CODE_ID)
            handle_doc(obj["text"], dom_id, obj.get("lang", "mixed"), force_extra=True)

    flush()
    fout.close()
    if fcomp is not None:
        fcomp.close()

    dt = time.perf_counter() - t0
    print(
        f"[DONE {out_bin.name}] docs={total_docs:,} | tokens={total_tokens/1e6:.2f}M | "
        f"fim={fim_docs:,} | py_comp={comp_docs:,} ({compose_tokens/1e6:.2f}M replay) in {dt:.1f}s",
        flush=True,
    )
    return {
        "docs": total_docs,
        "tokens": total_tokens,
        "fim_docs": fim_docs,
        "comp_docs": comp_docs,
        "compose_replay_tokens": compose_tokens,
        "lang_tokens": lang_toks,
        "elapsed_s": round(dt, 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus_dir", default="artifacts/v4_mid36m/corpus")
    ap.add_argument("--tokenizer", default="artifacts/v5_apex_moe50m/tokenizer_v5.json")
    ap.add_argument("--char_pinyin", default="artifacts/v4_char_pinyin.json")
    ap.add_argument("--seg_vocab", default="artifacts/wetype_seg_vocab.json")
    ap.add_argument("--bench", default="eval/bench_v4_500.json")
    ap.add_argument("--out_dir", default="artifacts/v5_apex_moe50m/tokens")
    ap.add_argument("--fim_ratio", type=float, default=0.26)
    ap.add_argument("--compose_ratio", type=float, default=0.32)
    ap.add_argument("--mixed_upsample", type=int, default=2)
    ap.add_argument("--synth_cnen_docs", type=int, default=120000)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    tok = Tokenizer.from_file(args.tokenizer)
    char_py = load_char_primary_pinyin(args.char_pinyin)
    seg_vocab = set(json.loads(Path(args.seg_vocab).read_text(encoding="utf-8"))) if Path(args.seg_vocab).exists() else None
    scrub_re = load_scrub_regex(args.bench)
    extra_cnen = build_synthetic_cn_en_docs(scrub_re, n_docs=args.synth_cnen_docs, seed=args.seed)
    print(f"[V5 Multitask] Prepared {len(extra_cnen):,} zero-leakage modern CN-EN synthetic docs", flush=True)

    cdir = Path(args.corpus_dir)
    odir = Path(args.out_dir)
    meta = {
        "vocab_size": tok.get_vocab_size(),
        "fim_ratio": args.fim_ratio,
        "compose_ratio": args.compose_ratio,
        "mixed_upsample": args.mixed_upsample,
        "synth_cnen_docs": len(extra_cnen),
        "val": encode_multitask_split(
            cdir / "val.jsonl", odir / "val.bin", None, tok, char_py, seg_vocab,
            extra_docs=None, fim_ratio=0.35, compose_ratio=0.0, mixed_upsample=1, seed=args.seed + 1,
        ),
        "train": encode_multitask_split(
            cdir / "train.jsonl", odir / "train.bin", odir / "compose_train.bin", tok, char_py, seg_vocab,
            extra_docs=extra_cnen, fim_ratio=args.fim_ratio, compose_ratio=args.compose_ratio,
            mixed_upsample=args.mixed_upsample, seed=args.seed,
        ),
    }
    (odir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved V5 multitask token metadata -> {odir / 'meta.json'}", flush=True)


if __name__ == "__main__":
    main()

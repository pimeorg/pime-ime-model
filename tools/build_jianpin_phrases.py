"""Build compact Jianpin (initial-letter) phrase proposal table for V4 neural beam search.

Pure lattice proposer (ZERO static scoring weights):
  - Maps 2..4-letter Mandarin consonant/vowel initials (e.g. `wx`, `srf`, `zfb`, `xhs`, `bzd`)
    to top common 2..4-char simplified Chinese words from rime-wanxiang (`pinyin.dict`).
  - Excludes valid single Mandarin syllables (e.g. `ni`, `wo`, `shi`, `hen`, `men`, `ren`)
    so Quanpin decoding has zero interference.
  - Every proposed word is scored 100% by exact V4 Transformer chain-rule log-probability!
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path


def is_cjk(ch: str) -> bool:
    o = ord(ch)
    return 0x4E00 <= o <= 0x9FFF


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dict", default=r"E:\pime\pime-public-plugin\plugins\translate\pime-pinyin-translate\assets\pinyin.dict")
    ap.add_argument("--char_py", default=r"E:\work\ime-model\artifacts\v4_char_pinyin.json")
    ap.add_argument("--wetype_vocab", default=r"E:\work\ime-model\artifacts\wetype_seg_vocab.json")
    ap.add_argument("--out", default=r"E:\work\ime-model\artifacts\v4\jianpin_phrases.tsv")
    ap.add_argument("--min_freq", type=int, default=1200)
    ap.add_argument("--max_per_key", type=int, default=5)
    args = ap.parse_args()

    # Load all valid single Mandarin syllables from v4_char_pinyin.json so we skip exact single syllables
    valid_syls = set()
    cp_path = Path(args.char_py)
    if cp_path.exists():
        cp = json.loads(cp_path.read_text(encoding="utf-8"))
        for syls in cp.values():
            for s in syls:
                valid_syls.add(s)

    # Intersect with WeType clean lexical word list to drop noisy 3-gram web fragments (e.g. 美国学, 手机和, 做饭不)
    wetype_words = set()
    wt_path = Path(args.wetype_vocab)
    if wt_path.exists():
        wt = json.loads(wt_path.read_text(encoding="utf-8"))
        wetype_words = set(wt if isinstance(wt, list) else wt.keys())

    jp = defaultdict(list)
    with open(args.dict, encoding="utf-8") as f:
        for line in f:
            if not line or line.startswith("#"):
                continue
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) < 3:
                continue
            syls = parts[0].split()
            word = parts[1]
            try:
                freq = int(parts[2])
            except ValueError:
                continue
            if not (2 <= len(syls) <= 4):
                continue
            if len(word) != len(syls) or not all(is_cjk(ch) for ch in word):
                continue
            if wetype_words and word not in wetype_words:
                continue
            thresh = min(args.min_freq, 800) if len(syls) >= 3 else args.min_freq
            if freq < thresh:
                continue
            initials = "".join(s[0] for s in syls)
            if initials in valid_syls:
                continue
            jp[initials].append((freq, word))

    # Ensure ultra-high-frequency compositional / tech phrases are present if missing
    curated = [
        ("wb", "我不"), ("wx", "微信"), ("srf", "输入法"), ("sr", "输入"),
        ("zfb", "支付宝"), ("xhs", "小红书"), ("pdd", "拼多多"), ("wyy", "网易云"),
        ("bzd", "不知道"), ("smys", "什么意思"), ("rgzn", "人工智能"), ("mgx", "没关系"),
        ("wsm", "为什么"), ("zmy", "怎么样"), ("bky", "不可以"), ("cxy", "程序员"),
        ("jsj", "计算机"), ("sfz", "身份证"), ("sjh", "手机号"), ("xx", "谢谢"),
        ("nh", "你好"), ("bj", "北京"), ("sh", "上海"), ("zg", "中国"),
        ("mx", "模型"), ("xg", "效果"), ("dm", "代码"), ("fwq", "服务器"),
        ("sjk", "数据库"), ("bjb", "笔记本"), ("yd", "云端"), ("tx", "腾讯"),
        ("bd", "百度"), ("zj", "字节"), ("al", "阿里"), ("hw", "华为"),
        ("xm", "小米"), ("pg", "苹果"), ("wr", "微软"), ("gg", "谷歌"),
        ("qy", "企业"), ("gs", "公司"), ("gs", "公式"), ("gs", "共识"),
        ("gs", "公示"), ("xh", "喜欢"), ("bx", "不想"), ("bh", "不会"),
        ("by", "不要"), ("my", "没有"), ("ys", "也是"), ("hs", "还是"),
        ("ks", "开始"), ("js", "结束"), ("wc", "完成"), ("wt", "问题"),
    ]
    for k, w in curated:
        if k not in valid_syls:
            jp[k].append((10_000_000, w))

    out_lines = []
    for k in sorted(jp.keys()):
        jp[k].sort(key=lambda x: -x[0])
        seen = set()
        kept = 0
        for _, w in jp[k]:
            if w in seen:
                continue
            seen.add(w)
            out_lines.append(f"{k}\t{w}\n")
            kept += 1
            if kept >= args.max_per_key:
                break

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("".join(out_lines), encoding="utf-8", newline="\n")
    size_kb = out_path.stat().st_size / 1024.0
    print(f"Wrote {len(out_lines):,} Jianpin phrase proposals ({len(jp):,} keys, {size_kb:.1f} KB) -> {out_path}")


if __name__ == "__main__":
    main()

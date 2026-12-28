"""
Train Tokenizer V4 (`V = 10,240`, 64-aligned) for Unified Streaming Neural IME:
  - IDs     0..31    (32): Control & domain tokens (<PAD>, <BOS>, <EOS>, <PRE>, <SUF>, <MID>, <APP_*>, <PY>, <OUT>, ...)
  - IDs    32..287  (256): Lossless byte-fallback tokens (<0x00>..<0xFF>) -> 0 UNK
  - IDs   288..6787 (6500): PURE SINGLE-CHAR CJK Unified Ideographs (ZERO 2-char Chinese merges!)
                            -> eliminates 1-tok/2-tok length bias permanently, enables O(1) pinyin-prefix bitmask
                               & shared first-char KV-cache, and keeps Cursor FIM 100% boundary-safe!
  - IDs  6788..6915 (128): Essential ASCII digits, punctuation, and fullwidth Chinese punctuation
  - IDs  6916..10239 (3324): English & technical BPE subwords (both spaced `▁word` & unspaced `word`, case-preserving)

Deterministic 6-branch pre-tokenization regex maps 1-to-1 to C11/JS runtimes:
  - Every single CJK char is isolated individually (`[\u4e00-\u9fff]`) so BPE can NEVER merge two Chinese chars!
  - English letter runs (`▁?[A-Za-z]+`) get BPE-merged for compact CN-EN mixed typing (`▁Python`, `Python`, `debug`, `PR`, `API`).
"""

import argparse
from collections import Counter
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tokenizers import Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers
from ime.config_v4 import SPECIAL_TOKENS_V4

# CRITICAL: `[\u4e00-\u9fff]` (WITHOUT `+`!) isolates every single CJK ideograph as an atomic pre-token!
PRE_REGEX_V4 = r"▁?[A-Za-z]+|[0-9]|[\u4e00-\u9fff]|[▁\t\r\n]+|[^\u4e00-\u9fffA-Za-z0-9▁\t\r\n]"

# Essential punctuation & symbols always kept as single tokens
ESSENTIAL_SYMBOLS = list(
    "0123456789"
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
    "▁\n\t.,!?;:'\"()[]{}+-*/=_@#$%^&|~`\\<>"
    "，。！？、；：“”‘’（）《》【】—…·￥「」『』～："
)


def collect_top_cjk_chars(corpus_files: list[str], target_cjk: int = 6500, max_lines: int = 2_000_000) -> list[str]:
    counts: Counter[str] = Counter()
    seen = 0
    for p in corpus_files:
        with open(p, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if seen >= max_lines:
                    break
                try:
                    txt = json.loads(line).get("text", "")
                except Exception:
                    txt = line
                for ch in txt:
                    if "\u4e00" <= ch <= "\u9fff":
                        counts[ch] += 1
                seen += 1
    top = [ch for ch, _ in counts.most_common(target_cjk)]
    # Pad with common GB2312 range if corpus slice had fewer unique chars
    if len(top) < target_cjk:
        tset = set(top)
        for cp in range(0x4E00, 0x9FA6):
            ch = chr(cp)
            if ch not in tset:
                top.append(ch)
                tset.add(ch)
                if len(top) >= target_cjk:
                    break
    return top[:target_cjk]


def iter_en_and_mixed_texts(corpus_files: list[str], max_lines: int = 1_500_000):
    count = 0
    for p in corpus_files:
        with open(p, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if count >= max_lines:
                    return
                try:
                    obj = json.loads(line)
                    txt = obj.get("text", "")
                except Exception:
                    txt = line.strip()
                if txt:
                    yield txt
                    count += 1


def train_tokenizer_v4(
    corpus_files: list[str],
    out_path: str,
    vocab_size: int = 10240,
    n_cjk: int = 6500,
    max_lines: int = 1_500_000,
):
    print(f"[TokV4] Collecting top-{n_cjk} CJK single characters from up to {max_lines:,} docs...", flush=True)
    top_cjk = collect_top_cjk_chars(corpus_files, target_cjk=n_cjk, max_lines=max_lines)

    byte_tokens = [f"<0x{b:02X}>" for b in range(256)]
    # Train a temporary BPE ONLY on English/symbols (CJK chars isolated so zero CJK merges can ever happen!)
    initial_alphabet = list(dict.fromkeys(top_cjk + ESSENTIAL_SYMBOLS))
    # Reserve exact slot count: 32 special + 256 bytes + len(initial_alphabet) + English BPE merges = vocab_size
    assert 32 + 256 + len(initial_alphabet) < vocab_size, (
        f"Base alphabet too large: 32 + 256 + {len(initial_alphabet)} >= {vocab_size}"
    )

    tok = Tokenizer(models.BPE(byte_fallback=True))
    tok.normalizer = normalizers.Sequence([normalizers.NFC(), normalizers.Replace(" ", "▁")])
    tok.pre_tokenizer = pre_tokenizers.Split(pattern=Regex(PRE_REGEX_V4), behavior="isolated")
    tok.decoder = decoders.Sequence([decoders.ByteFallback(), decoders.Fuse(), decoders.Replace("▁", " ")])

    all_special = list(SPECIAL_TOKENS_V4) + byte_tokens
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=3,
        special_tokens=all_special,
        initial_alphabet=initial_alphabet,
        limit_alphabet=len(initial_alphabet) + 64,
        max_token_length=16,
        show_progress=True,
    )

    print(
        f"[TokV4] Training V4 single-char-CN + EN-BPE tokenizer (vocab={vocab_size}, cjk1={len(top_cjk)}, "
        f"init_alpha={len(initial_alphabet)})...",
        flush=True,
    )
    tok.train_from_iterator(iter_en_and_mixed_texts(corpus_files, max_lines=max_lines), trainer=trainer)

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    tok.save(out_path)

    # Mark <0x00>..<0xFF> byte tokens as non-special so decode(skip_special_tokens=True) preserves rare CJK & Emoji!
    tj = json.loads(Path(out_path).read_text(encoding="utf-8"))
    for at in tj.get("added_tokens", []):
        if at.get("content", "").startswith("<0x") and at.get("content", "").endswith(">"):
            at["special"] = False
    Path(out_path).write_text(json.dumps(tj, ensure_ascii=False), encoding="utf-8")
    tok = Tokenizer.from_file(out_path)

    vocab = tok.get_vocab()
    n_cjk_1 = sum(1 for k in vocab if len(k) == 1 and "\u4e00" <= k <= "\u9fff")
    n_cjk_multi = sum(1 for k in vocab if len(k) > 1 and any("\u4e00" <= c <= "\u9fff" for c in k))
    n_en = sum(1 for k in vocab if any("a" <= c.lower() <= "z" for c in k) and not k.startswith("<"))
    n_byte = sum(1 for k in vocab if k.startswith("<0x") and k.endswith(">"))
    print(
        f"[TokV4 DONE] total={len(vocab)} | CJK-1char={n_cjk_1} | CJK-multi={n_cjk_multi} (MUST BE 0!) | "
        f"EN-subword={n_en} | ByteFallback={n_byte} | Special={len(SPECIAL_TOKENS_V4)}",
        flush=True,
    )
    assert n_cjk_multi == 0, f"ERROR: Found {n_cjk_multi} multi-CJK tokens!"

    # Sanity & round-trip verification
    tests = [
        "为什么不行，我好像忘了把架构和模型部署到线上。",
        "帮我 review 一下这个 PR，拼音debug 和 Python 脚本里有个 bug。",
        "<PRE>这个<SUF>安排在明天下午三点<MID>会议",
        "生僻字与Emoji：龘靐🚀",
    ]
    for s in tests:
        enc = tok.encode(s)
        dec = tok.decode(enc.ids, skip_special_tokens=False)
        assert dec == s, f"Round-trip mismatch: {s!r} -> {dec!r}"
        print(f"  OK len={len(enc.ids):2d} | {s}\n     {enc.tokens[:20]}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", nargs="+", required=True)
    ap.add_argument("--out", default="artifacts/v4/tokenizer_v4.json")
    ap.add_argument("--vocab_size", type=int, default=10240)
    ap.add_argument("--n_cjk", type=int, default=6500)
    ap.add_argument("--max_lines", type=int, default=1_500_000)
    args = ap.parse_args()
    train_tokenizer_v4(args.corpus, args.out, args.vocab_size, args.n_cjk, args.max_lines)

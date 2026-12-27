"""
Train a custom 12,288-vocab CN-EN Byte-Fallback Unicode BPE tokenizer specifically
engineered for ultra-small bilingual IME context prediction.

Key properties:
  - Vocab size: 12,288 (exact multiple of 64/128 for SIMD alignment)
  - 16 special IME tokens (PAD, BOS, EOS, PRE, SUF, MID, APP_IM, APP_DOC, APP_CODE, APP_SEARCH, ...)
  - 256 byte-fallback tokens (<0x00>..<0xFF>) -> 0 UNK, 100% lossless round-trip
  - NFC normalization (preserves fullwidth Chinese punctuation ，。！？)
  - Metaspace replacement (' ' -> '▁') so spaces never collide with BPE merge formatting
    and leading-space English tokens (e.g. '▁Python', '▁PR') are learned natively
  - Deterministic 5-branch pre-tokenization regex that maps 1-to-1 to a 30-line C11/JS state machine
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tokenizers import Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers
from ime.config import SPECIAL_TOKENS

# Matches (after replacing ASCII space ' ' with '▁'):
#   1. Optional leading '▁' + ASCII letters (English words, case-sensitive)
#   2. Single ASCII digit (never waste vocab slots on multi-digit numbers)
#   3. Contiguous CJK Unified Ideographs (single-char alphabet + high-freq 2-3 char Chinese words)
#   4. Contiguous whitespace/metaspace
#   5. Any other single character (punctuation, symbols, emoji)
PRE_REGEX_METASPACE = r"▁?[A-Za-z]+|[0-9]|[\u4e00-\u9fff]+|[▁\t\r\n]+|[^\u4e00-\u9fffA-Za-z0-9▁\t\r\n]"


def iter_jsonl_texts(paths: list[str], max_lines: int = 800_000):
    count = 0
    for p in paths:
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                if count >= max_lines:
                    return
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    txt = obj.get("text", "")
                except Exception:
                    txt = line
                if txt:
                    yield txt
                    count += 1


def train_ime_tokenizer(corpus_files: list[str], out_path: str, vocab_size: int = 12288, max_lines: int = 1_000_000):
    tok = Tokenizer(models.BPE(byte_fallback=True))
    tok.normalizer = normalizers.Sequence(
        [
            normalizers.NFC(),
            normalizers.Replace(" ", "▁"),
        ]
    )
    tok.pre_tokenizer = pre_tokenizers.Split(
        pattern=Regex(PRE_REGEX_METASPACE),
        behavior="isolated",
    )
    tok.decoder = decoders.Sequence(
        [
            decoders.ByteFallback(),
            decoders.Fuse(),
            decoders.Replace("▁", " "),
        ]
    )

    # Guarantee all 256 byte-fallback tokens (<0x00>..<0xFF>) are registered at IDs 16..271
    # so models.BPE(byte_fallback=True) encodes rare CJK chars & Emoji losslessly with 0 UNK!
    byte_tokens = [f"<0x{b:02X}>" for b in range(256)]
    all_special = list(SPECIAL_TOKENS) + byte_tokens

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=3,
        special_tokens=all_special,
        limit_alphabet=5600,
        max_token_length=16,
        show_progress=True,
    )

    print(f"[Tokenizer] Training BPE (vocab={vocab_size}, limit_alphabet=5600, byte_fallback=256) on up to {max_lines:,} docs...")
    tok.train_from_iterator(iter_jsonl_texts(corpus_files, max_lines=max_lines), trainer=trainer)

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    tok.save(out_path)
    # Mark <0x00>..<0xFF> byte tokens as non-special so decode(skip_special_tokens=True) preserves rare CJK & Emoji!
    tj = json.loads(Path(out_path).read_text(encoding="utf-8"))
    for at in tj.get("added_tokens", []):
        if at.get("content", "").startswith("<0x") and at.get("content", "").endswith(">"):
            at["special"] = False
    Path(out_path).write_text(json.dumps(tj, ensure_ascii=False), encoding="utf-8")
    tok = Tokenizer.from_file(out_path)
    print(f"[Tokenizer] Saved to {out_path} (final vocab size = {tok.get_vocab_size()})")

    # Sanity & round-trip verification
    tests = [
        "今天天气真不错，下午去喝杯咖啡吧！",
        "帮我 review 一下这个 PR，Python 脚本里有个 bug。",
        "用 RTX 5060 训练一个 3.5MB 的中英混输输入法模型！",
        "API接口返回500，查一下Docker日志。",
        "Hello world! Let's deploy v2.1 to production 🚀",
        "<APP_IM>晚上吃什么？<APP_CODE>git commit -m 'fix bug'",
        "<PRE>今天去<SUF>吃午饭<MID>楼下食堂",
        "生僻字测试：龘靐齉爩𠀀",
    ]
    print("\n=== TOKENIZER SANITY & ROUND-TRIP CHECK ===")
    for s in tests:
        enc = tok.encode(s)
        dec = tok.decode(enc.ids, skip_special_tokens=False)
        # Note: tokenizers.decode with skip_special_tokens=False preserves special tokens cleanly
        ok = (dec == s)
        print(f"OK={str(ok):5s} len={len(enc.ids):2d} | {s}")
        print(f"         tokens={enc.tokens[:18]}")
        if not ok:
            print(f"         DECODED_MISMATCH: {repr(dec)}")

    # Composition stats
    vocab = tok.get_vocab()
    n_cjk_1 = sum(1 for k in vocab if len(k) == 1 and "\u4e00" <= k <= "\u9fff")
    n_cjk_multi = sum(1 for k in vocab if len(k) > 1 and all("\u4e00" <= c <= "\u9fff" for c in k))
    n_en = sum(1 for k in vocab if any("a" <= c.lower() <= "z" for c in k) and not k.startswith("<"))
    n_byte = sum(1 for k in vocab if k.startswith("<0x") and k.endswith(">"))
    print(
        f"\n[Vocab Stats] total={len(vocab)} | CJK-1char={n_cjk_1} | CJK-word={n_cjk_multi} | "
        f"EN-subword={n_en} | ByteFallback={n_byte} | Special={len(SPECIAL_TOKENS)}"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", nargs="+", required=True)
    ap.add_argument("--out", default="artifacts/tokenizer.json")
    ap.add_argument("--vocab_size", type=int, default=12288)
    ap.add_argument("--max_lines", type=int, default=1_000_000)
    args = ap.parse_args()
    train_ime_tokenizer(args.corpus, args.out, args.vocab_size, args.max_lines)

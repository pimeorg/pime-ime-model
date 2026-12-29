"""
Prepare V4 Tokenized Memmap Shards (`train.bin` / `val.bin`, uint16) using Tokenizer V4 (`V = 10,240`).

Each document is formatted natively for BOTH Causal LM (60%) AND Cursor Arbitrary-Position FIM (40%):
  - Causal (60%):  <BOS> <APP_*> text <EOS>
  - Cursor FIM (40%): <BOS> <APP_*> <PRE> left <SUF> right <MID> mid <EOS>
    (split at random character boundary — NEVER breaks Chinese tokenization because V4 Chinese is 1-char/token!)

Outputs:
  - `<out_dir>/train.bin` (uint16 contiguous memmap)
  - `<out_dir>/val.bin`   (uint16 contiguous memmap)
  - `<out_dir>/meta.json` (exact token counts, domain breakdown, FIM ratio)
"""

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ime.config_v4 import (
    APP_DOC_ID,
    BOS_ID,
    DOMAIN_TO_TOKEN_ID_V4,
    EOS_ID,
    MID_ID,
    PRE_ID,
    SUF_ID,
)


def _snap_word_boundary_fim(txt: str, seg_vocab: set[str] | None, rng: random.Random) -> tuple[str, str, str]:
    """
    Pick a Cursor FIM span `(left, mid, right)`.
    When `seg_vocab` is provided, 85% of splits snap to clean FMM Chinese word / ASCII word boundaries
    so the model learns whole-word cursor disambiguation instead of mid-word chops!
    """
    n = len(txt)
    if seg_vocab and rng.random() < 0.85:
        spans = []
        pos = 0
        while pos < n:
            ch = txt[pos]
            if ("a" <= ch <= "z") or ("A" <= ch <= "Z"):
                end = pos + 1
                while end < n and (("a" <= txt[end] <= "z") or ("A" <= txt[end] <= "Z")):
                    end += 1
                if end - pos >= 2 and pos >= 1 and end <= n - 1:
                    spans.append((pos, end))
                pos = end
                continue
            m = 1
            if pos + 4 <= n and txt[pos : pos + 4] in seg_vocab:
                m = 4
            elif pos + 3 <= n and txt[pos : pos + 3] in seg_vocab:
                m = 3
            elif pos + 2 <= n and txt[pos : pos + 2] in seg_vocab:
                m = 2
            if m >= 2 and pos >= 1 and pos + m <= n - 1:
                spans.append((pos, pos + m))
            pos += m
        if spans:
            if rng.random() < 0.75 or len(spans) < 2:
                s, e = rng.choice(spans)
            else:
                idx = rng.randint(0, len(spans) - 2)
                s = spans[idx][0]
                e = min(n - 1, spans[idx + 1][1])
            return txt[:s], txt[s:e], txt[e:]

    span_len = rng.randint(1, min(4, n - 4)) if rng.random() < 0.65 else rng.randint(5, min(12, n - 4))
    lo = 1 if rng.random() < 0.85 else 0
    hi = max(lo, n - span_len - 1)
    pos = rng.randint(lo, hi)
    return txt[:pos], txt[pos : pos + span_len], txt[pos + span_len :]


def encode_split(
    jsonl_path: Path,
    out_bin: Path,
    tok: Tokenizer,
    fim_ratio: float = 0.40,
    seed: int = 2026,
    batch_size: int = 16384,
    seg_vocab: set[str] | None = None,
    mixed_upsample: int = 1,
) -> dict:
    rng = random.Random(seed)
    t0 = time.perf_counter()
    total_tokens = 0
    total_docs = 0
    fim_docs = 0
    lang_toks = {"zh": 0, "mixed": 0, "en": 0}

    out_bin.parent.mkdir(parents=True, exist_ok=True)
    with open(jsonl_path, "r", encoding="utf-8") as fin, open(out_bin, "wb") as fout:
        buf_causal: list[tuple[str, int, str]] = []
        buf_fim: list[tuple[str, str, str, int, str]] = []

        def flush():
            nonlocal total_tokens, fim_docs
            out_arrs = []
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
            if out_arrs:
                rng.shuffle(out_arrs)
                fout.write(np.concatenate(out_arrs).tobytes())

        for line in fin:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            txt = obj.get("text", "")
            if len(txt) < 6:
                continue
            dom_id = DOMAIN_TO_TOKEN_ID_V4.get(obj.get("domain", "doc"), APP_DOC_ID)
            lang = obj.get("lang", "zh")
            total_docs += 1

            # Decide Causal vs Arbitrary-Position Cursor FIM (upsample real mixed CN-EN docs if requested!)
            reps = mixed_upsample if lang == "mixed" else 1
            for _ in range(reps):
                if len(txt) >= 12 and rng.random() < fim_ratio:
                    left, mid, right = _snap_word_boundary_fim(txt, seg_vocab, rng)
                    buf_fim.append((left, mid, right, dom_id, lang))
                else:
                    buf_causal.append((txt, dom_id, lang))

            if len(buf_causal) + len(buf_fim) >= batch_size:
                flush()
                if total_docs % 500_000 < batch_size:
                    dt = time.perf_counter() - t0
                    print(
                        f"  [{out_bin.name}] docs={total_docs:,} | tokens={total_tokens/1e6:.1f}M "
                        f"| fim={fim_docs:,} | {total_tokens/max(dt,1e-3)/1e6:.2f}M tok/s",
                        flush=True,
                    )
        flush()

    dt = time.perf_counter() - t0
    print(
        f"[DONE {out_bin.name}] docs={total_docs:,} | tokens={total_tokens:,} ({total_tokens/1e6:.2f}M) "
        f"| fim={fim_docs:,} ({100*fim_docs/max(1,total_docs):.1f}%) in {dt:.1f}s",
        flush=True,
    )
    return {
        "docs": total_docs,
        "tokens": total_tokens,
        "fim_docs": fim_docs,
        "lang_tokens": lang_toks,
        "elapsed_s": round(dt, 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus_dir", default="artifacts/v4/corpus")
    ap.add_argument("--tokenizer", default="artifacts/v4/tokenizer_v4.json")
    ap.add_argument("--out_dir", default="artifacts/v4/tokens")
    ap.add_argument("--fim_ratio", type=float, default=0.40)
    ap.add_argument("--seg_vocab", default="", help="Optional seg_vocab.json for word-boundary FIM snapping")
    ap.add_argument("--mixed_upsample", type=int, default=1, help="Upsample factor for real CN-EN mixed docs in train")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    tok = Tokenizer.from_file(args.tokenizer)
    seg_vocab = set(json.loads(Path(args.seg_vocab).read_text(encoding="utf-8"))) if (args.seg_vocab and Path(args.seg_vocab).exists()) else None
    cdir = Path(args.corpus_dir)
    odir = Path(args.out_dir)

    meta = {
        "vocab_size": tok.get_vocab_size(),
        "fim_ratio": args.fim_ratio,
        "word_boundary_fim": bool(seg_vocab),
        "mixed_upsample": args.mixed_upsample,
        "val": encode_split(cdir / "val.jsonl", odir / "val.bin", tok, fim_ratio=args.fim_ratio, seed=args.seed + 1, seg_vocab=seg_vocab, mixed_upsample=1),
        "train": encode_split(cdir / "train.jsonl", odir / "train.bin", tok, fim_ratio=args.fim_ratio, seed=args.seed, seg_vocab=seg_vocab, mixed_upsample=args.mixed_upsample),
    }
    (odir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved token metadata -> {odir / 'meta.json'}", flush=True)


if __name__ == "__main__":
    main()

"""
Convert cleaned JSONL corpus into fast packed uint16 binary token files (train.bin, val.bin)
with domain tags (<APP_IM>, <APP_DOC>, <APP_CODE>, <APP_SEARCH>) and 15% dynamic Mini-FIM
(<PRE> left <SUF> right <MID> middle) cursor-editing augmentation.
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ime.config import BOS_ID, DOMAIN_TO_TOKEN_ID, EOS_ID, MID_ID, PRE_ID, SUF_ID


def maybe_make_fim(ids: list[int], rng: random.Random) -> list[int]:
    """Transform 15% of medium-length sequences into <PRE> left <SUF> right <MID> middle."""
    n = len(ids)
    if n < 12 or n > 192:
        return ids
    # Choose a realistic cursor-edit span of 2..min(16, n//3) tokens in the middle
    span_len = rng.randint(2, min(16, max(2, n // 3)))
    start = rng.randint(2, n - span_len - 2)
    end = start + span_len
    left = ids[:start]
    mid = ids[start:end]
    right = ids[end:]
    return [PRE_ID] + left + [SUF_ID] + right + [MID_ID] + mid


def encode_split(
    jsonl_path: str,
    tokenizer_path: str,
    out_bin_path: str,
    fim_prob: float = 0.15,
    seed: int = 42,
    batch_size: int = 4096,
):
    tok = Tokenizer.from_file(tokenizer_path)
    rng = random.Random(seed)
    Path(out_bin_path).parent.mkdir(parents=True, exist_ok=True)

    total_docs = 0
    total_tokens = 0
    fim_docs = 0
    t0 = time.perf_counter()

    texts_buf = []
    domains_buf = []

    with open(jsonl_path, "r", encoding="utf-8") as fin, open(out_bin_path, "wb") as fout:

        def flush():
            nonlocal total_docs, total_tokens, fim_docs
            if not texts_buf:
                return
            encs = tok.encode_batch(texts_buf)
            chunk = []
            for dom, enc in zip(domains_buf, encs):
                ids = enc.ids
                if len(ids) < 3:
                    continue
                dom_id = DOMAIN_TO_TOKEN_ID.get(dom, None)
                if fim_prob > 0.0 and rng.random() < fim_prob:
                    body = maybe_make_fim(ids, rng)
                    if body is not ids:
                        fim_docs += 1
                else:
                    body = ids

                seq = [BOS_ID]
                if dom_id is not None and rng.random() < 0.85:
                    # 85% with explicit <APP_*> tag, 15% untagged so model also works cleanly without domain hint
                    seq.append(dom_id)
                seq.extend(body)
                seq.append(EOS_ID)
                chunk.extend(seq)
                total_docs += 1

            if chunk:
                arr = np.asarray(chunk, dtype=np.uint16)
                fout.write(arr.tobytes())
                total_tokens += len(chunk)

            texts_buf.clear()
            domains_buf.clear()

        for line in fin:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            texts_buf.append(obj["text"])
            domains_buf.append(obj.get("domain", "doc"))
            if len(texts_buf) >= batch_size:
                flush()
                if total_docs % 200_000 < batch_size:
                    dt = time.perf_counter() - t0
                    print(
                        f"  [{Path(out_bin_path).name}] docs={total_docs:,} tokens={total_tokens:,} "
                        f"({total_tokens/max(dt,1e-3)/1e6:.2f}M tok/s)",
                        flush=True,
                    )
        flush()

    dt = time.perf_counter() - t0
    mb = Path(out_bin_path).stat().st_size / (1024 * 1024)
    print(
        f"[Done] {out_bin_path}: docs={total_docs:,} (FIM={fim_docs:,}) | "
        f"tokens={total_tokens:,} ({total_tokens/1e6:.2f}M) | {mb:.1f} MB in {dt:.1f}s"
    )
    return {"docs": total_docs, "fim_docs": fim_docs, "tokens": total_tokens, "mb": round(mb, 2)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_jsonl", required=True)
    ap.add_argument("--val_jsonl", required=True)
    ap.add_argument("--tokenizer", default="artifacts/tokenizer.json")
    ap.add_argument("--out_dir", default="artifacts/tokens")
    ap.add_argument("--fim_prob", type=float, default=0.15)
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    meta = {}
    meta["train"] = encode_split(args.train_jsonl, args.tokenizer, str(out / "train.bin"), fim_prob=args.fim_prob, seed=42)
    meta["val"] = encode_split(args.val_jsonl, args.tokenizer, str(out / "val.bin"), fim_prob=0.15, seed=123)
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

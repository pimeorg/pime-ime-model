"""
Live End-to-End C11 AVX2 Runtime Evaluation of Trained V4 `.imebin v2` Models:
  1. Runs all 500 cases of `eval/bench_v4_500.json` directly inside `ime_engine_v4.dll` (4T AVX2)
     and reports Top-1 / Top-3 / ECE* + real desktop CPU P50 / P95 ms!
  2. Runs real per-keystroke streaming mixed-Pinyin + mixed-English decoding (`ime_v4_decode_stream`)
     and arbitrary-position cursor association directly in C11, reporting exact per-keystroke ms!
"""

import argparse
import ctypes
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_v4_parity_bench import CandV4, ModelInfo, bind_dll

DOM_MAP = {"im": 6, "doc": 7, "code": 8, "search": 9, "mail": 10, "term": 11}


def compute_ece(probs: np.ndarray, corrects: np.ndarray, n_bins: int = 10) -> float:
    ece = 0.0
    n = len(probs)
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        mask = (probs >= lo) & (probs <= hi if b == n_bins - 1 else probs < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(corrects[mask].mean()) - float(probs[mask].mean()))
    return round(ece, 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--imebin", default="artifacts/v4/mini_14m_v4_distill_q4.imebin")
    ap.add_argument("--en_dict", default="artifacts/english_30k.dict")
    ap.add_argument("--bench", default="eval/bench_v4_500.json")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--temp", type=float, default=1.15)
    args = ap.parse_args()

    dll = bind_dll(str(Path("runtime/c/ime_engine_v4.dll").resolve()))
    cm = dll.ime_v4_model_load_file(args.imebin.encode("utf-8"))
    assert cm, f"Failed to load {args.imebin}"
    info = ModelInfo()
    dll.ime_v4_model_get_info(cm, ctypes.byref(info))
    if Path(args.en_dict).exists():
        n_en = dll.ime_v4_model_load_en_dict(cm, args.en_dict.encode("utf-8"), 20000)
    else:
        n_en = 0
    print(
        f"[C11 V4] Loaded {args.imebin} ({Path(args.imebin).stat().st_size/1024/1024:.2f} MB) | "
        f"V={info.vocab_size} D={info.hidden_dim} L={info.n_layers} E={info.n_experts} k={info.top_k} "
        f"PYAX={info.pyax_entries} EN_dict=+{n_en} threads={args.threads}"
    )

    ctx = dll.ime_v4_ctx_create(cm, args.threads)

    # 1. Full 500-case C11 Accuracy & Real CPU Latency Gate
    bench_items = json.loads(Path(args.bench).read_text(encoding="utf-8"))
    cats = {}
    ok1_all = ok3_all = 0
    times_total = []
    times_score_only = []
    p1s, c1s = [], []

    for it in bench_items:
        dom = DOM_MAP.get(it["domain"], 6)
        bef = it["before"].encode("utf-8")
        aft = it["after"].encode("utf-8")
        cands = it["candidates"]

        # Build bilingual variants (unspaced + spaced English) just like PIME runtime
        v_texts = []
        v_owner = []
        for ci, c in enumerate(cands):
            v_texts.append(c)
            v_owner.append(ci)
            if it["before"] and c and all(ord(ch) < 128 for ch in c) and any(ch.isalpha() for ch in c):
                v_texts.append(" " + c)
                v_owner.append(ci)

        c_arr = (ctypes.c_char_p * len(v_texts))(*[t.encode("utf-8") for t in v_texts])
        out_lps = (ctypes.c_float * len(v_texts))()

        t0 = time.perf_counter()
        if aft:
            dll.ime_v4_ctx_set_fim(ctx, bef, aft, dom)
        else:
            dll.ime_v4_ctx_sync_prefix(ctx, bef, dom)
        t1 = time.perf_counter()
        dll.ime_v4_score_candidates(ctx, c_arr, len(v_texts), args.temp, out_lps, None)
        t2 = time.perf_counter()

        times_total.append((t2 - t0) * 1000)
        times_score_only.append((t2 - t1) * 1000)

        scores = [-1e9] * len(cands)
        for vi, ci in enumerate(v_owner):
            if float(out_lps[vi]) > scores[ci]:
                scores[ci] = float(out_lps[vi])

        order = sorted(range(len(cands)), key=lambda j: -scores[j])
        accepted = set(it.get("accepted_set", [it["expected"]]))
        ok1 = 1 if cands[order[0]] in accepted else 0
        ok3 = 1 if any(cands[j] in accepted for j in order[:3]) else 0
        ok1_all += ok1
        ok3_all += ok3
        cs = cats.setdefault(it["category"], [0, 0])
        cs[0] += ok1
        cs[1] += 1

        z = np.array(scores, dtype=np.float64) / args.temp
        z -= np.max(z)
        e = np.exp(z)
        p1s.append(float(np.max(e) / np.sum(e)))
        c1s.append(ok1)

    ece = compute_ece(np.array(p1s), np.array(c1s))
    by_cat = {k: round(100.0 * v[0] / v[1], 1) for k, v in cats.items()}
    print(
        f"\n[C11 500-Case Gate] Top-1={100*ok1_all/len(bench_items):.2f}% | "
        f"Top-3={100*ok3_all/len(bench_items):.2f}% | ECE(T={args.temp})={ece:.4f}\n"
        f"  By Cat: {by_cat}\n"
        f"  CPU Latency (rescore-only, hot prefix KV): P50={np.median(times_score_only):.2f} ms, P95={np.percentile(times_score_only, 95):.2f} ms\n"
        f"  CPU Latency (cold full prefix + rescore) : P50={np.median(times_total):.2f} ms, P95={np.percentile(times_total, 95):.2f} ms"
    )

    # 2. Live C11 Per-Keystroke Streaming Mixed-Pinyin + Mixed-English Trace & Latency!
    print("\n================ LIVE C11 PER-KEYSTROKE STREAMING DECODER ================")
    stream_cases = [
        ("im", "", "", "pin'y", 6),
        ("code", "我准备", "", "woyongpython", 6),
        ("code", "", "", "bangworeviewyixiazhegepr", 6),
        ("im", "", "", "wozenmeganjuezhemoxingxiaoguohenchane", 6),
        ("doc", "双方达成", "", "gongshi", 6),
        ("doc", "数学题的", "", "gongshi", 6),
        ("doc", "这个", "安排在明天下午三点", "huiyi", 6),
    ]
    all_key_ms = []
    out_c = (CandV4 * 5)()
    for dom_s, before, after, keys, bw in stream_cases:
        dom = DOM_MAP.get(dom_s, 6)
        if after:
            dll.ime_v4_ctx_set_fim(ctx, before.encode("utf-8"), after.encode("utf-8"), dom)
        else:
            dll.ime_v4_ctx_sync_prefix(ctx, before.encode("utf-8"), dom)
        per_key = []
        last_res = []
        mid_snap = None
        for idx in range(1, len(keys) + 1):
            pref = keys[:idx].encode("utf-8")
            t0 = time.perf_counter()
            n = dll.ime_v4_decode_stream(ctx, pref, bw, 5, args.temp, out_c)
            dt = (time.perf_counter() - t0) * 1000
            per_key.append(dt)
            all_key_ms.append(dt)
            last_res = [(out_c[i].text.decode("utf-8", errors="ignore"), round(float(out_c[i].prob), 3)) for i in range(n)]
            if idx == len(keys) - 1 and len(keys) >= 6:
                mid_snap = (keys[:idx], last_res[:2])
        print(
            f"  ctx=({before!r}|{after!r}) keys={keys!r} | "
            f"key P50={np.median(per_key):.2f} ms, P95={np.percentile(per_key, 95):.2f} ms"
        )
        if mid_snap:
            print(f"     @-1 key ({mid_snap[0]}): {mid_snap[1]}")
        print(f"     FINAL: {last_res[:4]}")

    print(
        f"\n[C11 Overall Per-Keystroke Streaming Latency across {len(all_key_ms)} keystrokes]: "
        f"P50={np.median(all_key_ms):.2f} ms | P95={np.percentile(all_key_ms, 95):.2f} ms | max={np.max(all_key_ms):.2f} ms"
    )

    dll.ime_v4_ctx_free(ctx)
    dll.ime_v4_model_free(cm)


if __name__ == "__main__":
    main()

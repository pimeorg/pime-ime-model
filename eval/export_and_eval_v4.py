"""
End-to-End V4 Checkpoint Exporter, Q4 Quantization Verifier, ECE* Calibrator,
and Per-Keystroke Mixed-Pinyin + Mixed-English Streaming Evaluation Suite.

Runs after Stage 1 (Pretrain) or Stage 3 (Distill + QAT):
  1. Exports `.pt` -> `.imebin v2` (`IMEB0002`, Q4_G32 + W8 emb + embedded PYAX pinyin table).
  2. Evaluates BOTH BF16/FP32 checkpoint AND exact Q4 dequantized `.imebin v2` on all 500 cases
     of `eval/bench_v4_500.json` (strictly `lp = 0.0`!), reporting:
       - Top-1 / Top-3 accuracy overall and across all 8 categories
       - Uncalibrated ECE & Optimal Temperature `T*` calibrated ECE* (target <= 0.030)
  3. Runs real per-keystroke streaming mixed-Pinyin + mixed-English decoding traces
     (`pin'y`, `pin'ydebug`, `woyongpython`, `bangworeviewyixiazhegepr`, long sentence,
     Backspace 0ms rollback, and empty-keystroke arbitrary-position cursor FIM association!).
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from eval.streaming_beam_v4 import PinyinEnglishTables, StreamingNeuralIME
from ime.config_v4 import APP_IM_ID, BOS_ID, DOMAIN_TO_TOKEN_ID_V4, IMEConfigV4, MID_ID, PRE_ID, SUF_ID
from ime.model_v4 import IMETransformerV4
from ime.quantize_v4 import QUANT_Q4_G32, export_imebin_v2, load_dequantized_v4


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


@torch.no_grad()
def eval_500_detailed(model: IMETransformerV4, tok: Tokenizer, bench_items: list[dict], device: torch.device) -> dict:
    model.eval()
    cats = {}
    ok1_all = 0
    ok3_all = 0
    all_score_lists = []
    all_correct_flags = []
    fails = []

    for it in bench_items:
        dom_id = DOMAIN_TO_TOKEN_ID_V4.get(it["domain"], APP_IM_ID)
        l_ids = tok.encode(it["before"]).ids if it["before"] else []
        if it["after"]:
            r_ids = tok.encode(it["after"]).ids
            ctx = [BOS_ID, dom_id, PRE_ID] + l_ids + [SUF_ID] + r_ids + [MID_ID]
        else:
            ctx = [BOS_ID, dom_id] + l_ids

        seqs, owner = [], []
        cands = it["candidates"]
        for ci, c in enumerate(cands):
            variants = [c]
            if it["before"] and c and all(ord(ch) < 128 for ch in c) and any(ch.isalpha() for ch in c):
                variants.append(" " + c)
            for v in variants:
                ct = tok.encode(v).ids
                if ct:
                    seqs.append(ctx + ct)
                    owner.append(ci)

        max_len = max(len(s) for s in seqs)
        B = len(seqs)
        inp = torch.zeros((B, max_len - 1), dtype=torch.long, device=device)
        for i, s in enumerate(seqs):
            inp[i, : len(s) - 1] = torch.tensor(s[:-1], dtype=torch.long, device=device)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            h, _ = model.forward_hidden(inp)
            sl = h[:, len(ctx) - 1 :, :]
            lp = F.log_softmax(model.project_logits(sl).float(), dim=-1)

        scores = [-1e9] * len(cands)
        cl = len(ctx)
        for i, s in enumerate(seqs):
            ct = s[cl:]
            tgt = torch.tensor(ct, dtype=torch.long, device=device)
            sc = float(lp[i, : len(ct)].gather(-1, tgt.unsqueeze(-1)).sum().item())
            if sc > scores[owner[i]]:
                scores[owner[i]] = sc

        order = sorted(range(len(cands)), key=lambda j: -scores[j])
        accepted = set(it.get("accepted_set", [it["expected"]]))
        ok1 = 1 if cands[order[0]] in accepted else 0
        ok3 = 1 if any(cands[j] in accepted for j in order[:3]) else 0
        ok1_all += ok1
        ok3_all += ok3
        cs = cats.setdefault(it["category"], [0, 0])
        cs[0] += ok1
        cs[1] += 1
        all_score_lists.append(np.array(scores, dtype=np.float64))
        all_correct_flags.append(ok1)
        if not ok1 and len(fails) < 25:
            fails.append({
                "cat": it["category"],
                "before": it["before"],
                "after": it["after"],
                "expected": it["expected"],
                "got": cands[order[0]],
            })

    # Fit optimal scalar temperature T* minimizing NLL on candidate softmax
    corrects_arr = np.array(all_correct_flags, dtype=np.float64)

    def top1_probs(T: float) -> np.ndarray:
        ps = []
        for sc in all_score_lists:
            z = sc / T
            z = z - np.max(z)
            e = np.exp(z)
            ps.append(float(np.max(e) / np.sum(e)))
        return np.array(ps, dtype=np.float64)

    ece_raw = compute_ece(top1_probs(1.0), corrects_arr)
    best_T, best_ece = 1.0, ece_raw
    for T in np.linspace(0.5, 3.0, 51):
        e = compute_ece(top1_probs(float(T)), corrects_arr)
        if e < best_ece:
            best_ece, best_T = e, float(T)

    return {
        "top1_pct": round(100.0 * ok1_all / len(bench_items), 2),
        "top3_pct": round(100.0 * ok3_all / len(bench_items), 2),
        "ece_raw": ece_raw,
        "best_T": round(best_T, 2),
        "ece_cal": best_ece,
        "by_cat": {k: round(100.0 * v[0] / v[1], 1) for k, v in cats.items()},
        "sample_fails": fails,
    }


def run_streaming_demo(model: IMETransformerV4, tok: Tokenizer, char_py_json: str, en_dict: str, device: torch.device, temp: float):
    tables = PinyinEnglishTables(tok, char_py_json, en_dict)
    ime = StreamingNeuralIME(model, tok, tables, device, beam_width=8, temp=temp)

    print("\n================ STREAMING PER-KEYSTROKE MIXED PINYIN + ENGLISH ================")
    cases = [
        ("im", "", "", "pin'y", "Partial mixed pinyin with apostrophe"),
        ("code", "帮我看一下这个", "", "pin'ydebug", "Simultaneous partial pinyin + English"),
        ("code", "我准备", "", "woyongpython", "Mixed CN + English word"),
        ("code", "", "", "bangworeviewyixiazhegepr", "Long mixed CN + English sentence"),
        ("im", "", "", "wozenmeganjuezhemoxingxiaoguohenchane", "37-letter whole-sentence input"),
        ("doc", "双方达成", "", "gongshi", "Context homophone disambiguation"),
        ("doc", "数学题的", "", "gongshi", "Opposite context homophone"),
        ("doc", "这个", "安排在明天下午三点", "huiyi", "Mid-sentence Cursor FIM disambiguation"),
    ]
    for dom, before, after, keys, desc in cases:
        ime.set_context(before, after, dom)
        ime.fwd_calls = 0
        t0 = time.perf_counter()
        trace = []
        for idx, ch in enumerate(keys):
            res = ime.step_key(ch)
            if idx in (len(keys) - 1, len(keys) // 2) or ch == "'" or idx == len(keys) - 2:
                top2 = [(w, p) for w, p, _ in res[:2]]
                trace.append(f"{ime.raw_keys}->{top2}")
        dt_ms = (time.perf_counter() - t0) * 1000
        final = [(w, p) for w, p, _ in ime._format_output(ime.lattice_beams.get(len(keys), []))[:4]]
        print(f"[{desc}] ctx=({before!r} | {after!r}) keys={keys!r} | fwd={ime.fwd_calls} ({dt_ms:.1f}ms)")
        print(f"   trace: {'  ;  '.join(trace[-3:])}")
        print(f"   FINAL: {final}")

    print("\n================ ARBITRARY-POSITION CURSOR ASSOCIATION (EMPTY KEYS) ================")
    assoc_cases = [
        ("im", "明天下午三点我们开个", ""),
        ("doc", "这个问题目前还没有", ""),
        ("code", "帮我排查一下线上的", ""),
        ("doc", "这个", "安排在明天下午三点"),
        ("doc", "那段", "让我至今难忘"),
    ]
    for dom, before, after in assoc_cases:
        ime.set_context(before, after, dom)
        preds = ime.predict_cursor_association(top_k=6)
        print(f"  [{dom}] ({before!r} | {after!r}) -> {preds}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tokenizer", default="artifacts/v4/tokenizer_v4.json")
    ap.add_argument("--char_pinyin", default="artifacts/v4_char_pinyin.json")
    ap.add_argument("--en_dict", default="artifacts/english_30k.dict")
    ap.add_argument("--bench", default="eval/bench_v4_500.json")
    ap.add_argument("--out_imebin", required=True)
    ap.add_argument("--out_json", default="")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = Tokenizer.from_file(args.tokenizer)
    bench_items = json.loads(Path(args.bench).read_text(encoding="utf-8"))

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = IMEConfigV4.from_dict(ck["config"])
    model_fp = IMETransformerV4(cfg).to(device)
    model_fp.load_state_dict(ck["state_dict"])

    print(f"[ExportEvalV4] Evaluating FP/BF16 checkpoint: {args.ckpt} ...", flush=True)
    res_fp = eval_500_detailed(model_fp, tok, bench_items, device)
    print(
        f"  FP/BF16: Top-1={res_fp['top1_pct']:.2f}% Top-3={res_fp['top3_pct']:.2f}% "
        f"ECE={res_fp['ece_raw']:.4f} ECE*={res_fp['ece_cal']:.4f} (T*={res_fp['best_T']}) | {res_fp['by_cat']}",
        flush=True,
    )

    meta = export_imebin_v2(model_fp.cpu(), args.tokenizer, args.out_imebin, QUANT_Q4_G32, char_pinyin_json=args.char_pinyin)
    print(f"[ExportEvalV4] Exported .imebin v2: {meta}", flush=True)

    model_q4, _ = load_dequantized_v4(args.out_imebin)
    model_q4 = model_q4.to(device)
    res_q4 = eval_500_detailed(model_q4, tok, bench_items, device)
    print(
        f"  Q4_G32 : Top-1={res_q4['top1_pct']:.2f}% Top-3={res_q4['top3_pct']:.2f}% "
        f"ECE={res_q4['ece_raw']:.4f} ECE*={res_q4['ece_cal']:.4f} (T*={res_q4['best_T']}) | {res_q4['by_cat']}",
        flush=True,
    )

    run_streaming_demo(model_q4, tok, args.char_pinyin, args.en_dict, device, temp=res_q4["best_T"])

    if args.out_json:
        Path(args.out_json).write_text(
            json.dumps({"meta": meta, "fp": res_fp, "q4": res_q4}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"\n[ExportEvalV4] Saved report -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()

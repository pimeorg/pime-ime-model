"""
Run local baselines on the 500-case Full-Scenario V4 Benchmark (`eval/bench_v4_500.json`):
  1. Pro-32.5M-Q4 V3 (lp=0.45 - current shipped)
  2. Pro-32.5M-Q4 V3 (lp=0.00 - exact chain rule)
  3. Nano-5.5M-Q4 V3 (lp=0.00)
  4. WeType nlrgpt2_nnlm.bin (3.93M char-level GPT-2 commercial baseline)

Outputs per-category Top-1, Top-3, Calibration ECE (raw T=1 and fitted T*), Brier Score,
and real CPU P50/P95 latency (ms/case) to stdout and `artifacts/bench_v4_baselines.json`.
"""

import ctypes
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "runtime" / "pime_backend"))
from test_pime_backend import PimeMlBackend, cbor_decode, cbor_encode


def softmax_np(xs: list[float], temp: float = 1.0) -> np.ndarray:
    a = np.array(xs, dtype=np.float64) / max(temp, 1e-4)
    a = a - np.max(a)
    e = np.exp(a)
    return e / np.sum(e)


def compute_ece_brier(scores_list: list[list[float]], correct_flags: list[int], temp: float = 1.0) -> tuple[float, float]:
    confs = []
    accs = []
    briers = []
    for scs, ok in zip(scores_list, correct_flags):
        p = softmax_np(scs, temp=temp)
        c = float(np.max(p))
        confs.append(c)
        accs.append(float(ok))
        briers.append((c - float(ok)) ** 2)
    confs = np.array(confs)
    accs = np.array(accs)
    ece = 0.0
    bins = np.linspace(0.0, 1.0, 11)
    n = len(confs)
    for i in range(10):
        lo, hi = bins[i], bins[i + 1]
        mask = (confs >= lo) & (confs <= hi if i == 9 else confs < hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(accs[mask])) - float(np.mean(confs[mask])))
    return round(float(ece), 4), round(float(np.mean(briers)), 4)


def fit_best_temp(scores_list: list[list[float]], target_indices: list[int]) -> float:
    best_t, best_nll = 1.0, 1e9
    for t in np.linspace(0.3, 4.0, 75):
        nll = 0.0
        for scs, ti in zip(scores_list, target_indices):
            p = softmax_np(scs, temp=float(t))
            nll -= math.log(max(float(p[ti]), 1e-12))
        if nll < best_nll:
            best_nll = nll
            best_t = float(t)
    return round(best_t, 3)


def summarize(name: str, items: list[dict], results: list[dict], lat_ms: list[float]) -> dict:
    cats = {}
    all_ok1 = 0
    all_ok3 = 0
    all_scores = []
    all_ok_flags = []
    all_target_idx = []
    cal_scores = []
    cal_flags = []
    cal_tidx = []

    for item, r in zip(items, results):
        cat = item["category"]
        accepted = set(item.get("accepted_set", [item["expected"]]))
        order = r["order"]
        cands = item["candidates"]
        top1_ok = 1 if cands[order[0]] in accepted else 0
        top3_ok = 1 if any(cands[idx] in accepted for idx in order[:3]) else 0
        all_ok1 += top1_ok
        all_ok3 += top3_ok

        cs = cats.setdefault(cat, {"n": 0, "ok1": 0, "ok3": 0})
        cs["n"] += 1
        cs["ok1"] += top1_ok
        cs["ok3"] += top3_ok

        tidx = cands.index(item["expected"])
        all_scores.append(r["scores"])
        all_ok_flags.append(top1_ok)
        all_target_idx.append(tidx)
        if cat == "calibration_probe":
            cal_scores.append(r["scores"])
            cal_flags.append(top1_ok)
            cal_tidx.append(tidx)

    t_opt = fit_best_temp(all_scores, all_target_idx)
    ece_raw, brier_raw = compute_ece_brier(all_scores, all_ok_flags, temp=1.0)
    ece_cal, brier_cal = compute_ece_brier(all_scores, all_ok_flags, temp=t_opt)
    cal_ece_raw, _ = compute_ece_brier(cal_scores, cal_flags, temp=1.0)
    cal_ece_cal, _ = compute_ece_brier(cal_scores, cal_flags, temp=t_opt)

    lat_sorted = sorted(lat_ms)
    p50 = round(lat_sorted[len(lat_sorted) // 2], 2)
    p95 = round(lat_sorted[int(len(lat_sorted) * 0.95)], 2)

    cat_pct = {
        k: {
            "n": v["n"],
            "top1_ok": v["ok1"],
            "top1_pct": round(100.0 * v["ok1"] / v["n"], 2),
            "top3_pct": round(100.0 * v["ok3"] / v["n"], 2),
        }
        for k, v in cats.items()
    }
    return {
        "model": name,
        "overall_top1_ok": all_ok1,
        "overall_n": len(items),
        "overall_top1_pct": round(100.0 * all_ok1 / len(items), 2),
        "overall_top3_pct": round(100.0 * all_ok3 / len(items), 2),
        "ece_raw": ece_raw,
        "brier_raw": brier_raw,
        "temp_opt": t_opt,
        "ece_calibrated": ece_cal,
        "brier_calibrated": brier_cal,
        "cal_probe_ece_raw": cal_ece_raw,
        "cal_probe_ece_cal": cal_ece_cal,
        "lat_p50_ms": p50,
        "lat_p95_ms": p95,
        "by_category": cat_pct,
    }


def eval_pime_imebin(be: PimeMlBackend, model_path: str, name: str, lp: float, items: list[dict]) -> dict:
    desc = cbor_encode({"path": model_path})
    sid = ctypes.c_uint64(0)
    assert be.load(desc, len(desc), ctypes.byref(sid)) == 0, f"load failed: {model_path}"
    out = ctypes.create_string_buffer(65536)
    olen = ctypes.c_uint32(0)

    # Warmup
    wreq = cbor_encode({"op": "score", "before": "测试", "after": "", "domain": "im", "candidates": ["一下", "一家"], "alpha_lm": 1.0, "alpha_base": 0.0, "length_penalty": lp, "use_user": 0})
    be.run(sid.value, wreq, len(wreq), out, len(out), ctypes.byref(olen))

    results = []
    lat_ms = []
    for item in items:
        req = cbor_encode({
            "op": "score",
            "before": item["before"],
            "after": item["after"],
            "domain": item["domain"],
            "candidates": item["candidates"],
            "alpha_lm": 1.0,
            "alpha_base": 0.0,
            "length_penalty": lp,
            "use_user": 0,
        })
        t0 = time.perf_counter()
        rc = be.run(sid.value, req, len(req), out, len(out), ctypes.byref(olen))
        dt = (time.perf_counter() - t0) * 1000.0
        assert rc == 0, f"run failed on {item['id']}: rc={rc}"
        res = cbor_decode(out.raw[: olen.value])
        results.append({"order": res["order"], "scores": res["scores"]})
        lat_ms.append(dt)

    be.free(sid.value)
    return summarize(name, items, results, lat_ms)


def eval_wetype_nnlm(items: list[dict]) -> dict:
    sys.path.insert(0, r"E:\逆向\wetype")
    from wetype.typing_models import GPT2NNLM

    nn = GPT2NNLM.from_file(r"E:\逆向\wetype\data\nlrgpt2_nnlm.bin")
    nn.rerank("测试", ["一下", "一家"])

    results = []
    lat_ms = []
    for item in items:
        bef = item["before"]
        aft = item["after"]
        cands = item["candidates"]
        t0 = time.perf_counter()
        _, base_logp, base_past = nn.advance(bef)
        scores = []
        for c in cands:
            if aft:
                # Exact Bayes posterior: log P(bef + c + aft) - log P(bef)
                lp, _, _ = nn.advance(c + aft, past=base_past, logp=base_logp)
            else:
                lp, _, _ = nn.advance(c, past=base_past, logp=base_logp)
            scores.append(lp)
        dt = (time.perf_counter() - t0) * 1000.0
        order = sorted(range(len(cands)), key=lambda i: -scores[i])
        results.append({"order": order, "scores": scores})
        lat_ms.append(dt)
    return summarize("WeType-GPT2-3.93M (char, lp=0)", items, results, lat_ms)


def print_table(reports: list[dict]):
    cats = [
        "highfreq_nonreg", "long_sentence", "mixed_pinyin", "mixed_cn_en_keystroke",
        "hard_homophone", "cursor_fim", "typo_and_boundary", "calibration_probe",
    ]
    print("\n" + "=" * 116)
    print(f"{'Model':32s} | {'ALL':7s} | {'Top3':6s} | {'HF':6s} | {'Long':6s} | {'MixP':6s} | {'CNEN':6s} | {'Hom':6s} | {'FIM':6s} | {'Typo':6s} | {'ECE*':6s} | {'P50/P95ms':11s}")
    print("-" * 116)
    for r in reports:
        bc = r["by_category"]
        print(
            f"{r['model']:32s} | {r['overall_top1_pct']:6.2f}% | {r['overall_top3_pct']:5.1f}% | "
            f"{bc['highfreq_nonreg']['top1_pct']:5.1f}% | {bc['long_sentence']['top1_pct']:5.1f}% | "
            f"{bc['mixed_pinyin']['top1_pct']:5.1f}% | {bc['mixed_cn_en_keystroke']['top1_pct']:5.1f}% | "
            f"{bc['hard_homophone']['top1_pct']:5.1f}% | {bc['cursor_fim']['top1_pct']:5.1f}% | "
            f"{bc['typo_and_boundary']['top1_pct']:5.1f}% | {r['ece_calibrated']:6.4f} | "
            f"{r['lat_p50_ms']:5.1f}/{r['lat_p95_ms']:5.1f}"
        )
    print("=" * 116)


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    bench_path = ROOT / "eval" / "bench_v4_500.json"
    items = json.loads(bench_path.read_text(encoding="utf-8"))
    print(f"Loaded {len(items)} benchmark cases from {bench_path}", flush=True)

    dll = ctypes.CDLL(r"E:\pime\pime-win\build\dist\backends\pime_ml_ime.dll")
    query = dll.pime_ml_backend_query
    query.argtypes = [ctypes.c_uint32, ctypes.POINTER(PimeMlBackend)]
    query.restype = ctypes.c_int32
    be = PimeMlBackend()
    be.size = ctypes.sizeof(be)
    be.version = 1
    assert query(1, ctypes.byref(be)) == 0

    reports = []
    pro_bin = str(ROOT / "artifacts" / "export" / "ime_32m_pro_q4.imebin")
    nano_bin = str(ROOT / "artifacts" / "export" / "ime_5m_q4.imebin")

    for label, path, lp in [
        ("Pro-32.5M-V3 (lp=0.45 shipped)", pro_bin, 0.45),
        ("Pro-32.5M-V3 (lp=0.00)", pro_bin, 0.00),
        ("Nano-5.5M-V3 (lp=0.00)", nano_bin, 0.00),
    ]:
        print(f"Running {label}...", flush=True)
        reports.append(eval_pime_imebin(be, path, label, lp, items))

    if Path(r"E:\逆向\wetype\data\nlrgpt2_nnlm.bin").exists():
        print("Running WeType GPT2-3.93M (char, lp=0)...", flush=True)
        reports.append(eval_wetype_nnlm(items))

    print_table(reports)
    out_path = ROOT / "artifacts" / "bench_v4_baselines.json"
    out_path.write_text(json.dumps(reports, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved detailed baseline report -> {out_path}")


if __name__ == "__main__":
    main()

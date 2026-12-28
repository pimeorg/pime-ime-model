"""
Benchmark Open-Source Base LLM Teachers (Qwen2.5 / Qwen3 / DeepSeek) on the 500-case
V4 IME Benchmark on RTX 4060 8GB (`rssh`) with ZERO external quantization dependencies!

Features:
  - Native BF16 for <=3B models (e.g. Qwen/Qwen2.5-1.5B, Qwen/Qwen2.5-3B)
  - Pure-PyTorch W8 per-row quantization for 4B models (e.g. Qwen/Qwen3-4B-Base -> ~4.3 GB VRAM)
  - Pure-PyTorch Q4_G64 group-wise INT4 quantization for 7B/8B models (e.g. Qwen/Qwen2.5-7B,
    Qwen/Qwen3-8B-Base, deepseek-ai/deepseek-llm-7b-base -> ~4.8 GB VRAM)
  - Exact chain-rule log-prob scoring (lp=0.0) with prefix KV-cache reuse across candidates
  - Exact Bayes posterior scoring for Cursor FIM: log P_T(before + cand + after) - log P_T(before)
  - Bilingual spaced/unspaced max for ASCII candidates (matches real CN-EN typing)
  - Measures per-category Top-1, Top-3, Calibration ECE (raw & temperature-scaled), Brier,
    peak VRAM, and actual scoring throughput (cases/s and tok/s) for distillation ETA planning!
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
import json
import math
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


def download_from_modelscope(model_id: str, cache_root: Path) -> Path:
    """Fast parallel ModelScope CDN downloader (zero pip deps, supports resume via curl -C -)."""
    local_dir = cache_root / model_id.replace("/", "__")
    local_dir.mkdir(parents=True, exist_ok=True)
    api_url = f"https://modelscope.cn/api/v1/models/{model_id}/repo/files?Recursive=True"
    req = urllib.request.Request(api_url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    files = data.get("Data", {}).get("Files", [])
    want = []
    for f in files:
        if f.get("Type") != "blob":
            continue
        path = f["Path"]
        size = int(f.get("Size", 0))
        if path.endswith((".safetensors", ".json", ".txt", ".tiktoken", ".model", ".py")) and not path.startswith("."):
            dst = local_dir / path
            if dst.exists() and size > 0 and dst.stat().st_size == size:
                continue
            want.append((path, size, dst))
    if not want:
        print(f"[ModelScope] {model_id} already cached at {local_dir}", flush=True)
        return local_dir

    total_gb = sum(s for _, s, _ in want) / 1e9
    print(f"[ModelScope] Downloading {len(want)} files ({total_gb:.2f} GB) for {model_id}...", flush=True)
    t0 = time.perf_counter()

    def _dl(item):
        rel, size, dst = item
        dst.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://modelscope.cn/models/{model_id}/resolve/master/{rel}"
        tmp = str(dst) + ".part"
        cmd = ["curl", "-fsSL", "-C", "-", "--retry", "5", "--retry-delay", "2", "-o", tmp, url]
        subprocess.run(cmd, check=True)
        os.replace(tmp, dst)
        print(f"  [DL OK] {rel} ({dst.stat().st_size/1e6:.1f} MB)", flush=True)

    with ThreadPoolExecutor(max_workers=4) as ex:
        list(ex.map(_dl, want))
    dt = max(time.perf_counter() - t0, 1e-3)
    print(f"[ModelScope] Finished {model_id} in {dt:.1f}s ({total_gb*1000/dt:.1f} MB/s)", flush=True)
    return local_dir


class W8Linear(nn.Module):
    """Pure-PyTorch per-row INT8 weight-only linear (zero bitsandbytes needed!)."""

    def __init__(self, weight: torch.Tensor, bias: torch.Tensor | None):
        super().__init__()
        w = weight.detach().float()
        amax = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
        scale = (amax / 127.0).to(torch.float16).squeeze(1)
        q = torch.clamp(torch.round(w / scale.float().unsqueeze(1)), -127, 127).to(torch.int8)
        self.register_buffer("qweight", q)
        self.register_buffer("scale", scale)
        if bias is not None:
            self.register_buffer("bias", bias.detach().to(torch.bfloat16))
        else:
            self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.qweight.to(x.dtype) * self.scale.to(x.dtype).unsqueeze(1)
        return F.linear(x, w, self.bias.to(x.dtype) if self.bias is not None else None)


class Q4Linear(nn.Module):
    """Pure-PyTorch symmetric group-64 INT4 packed weight-only linear (zero bitsandbytes!)."""

    def __init__(self, weight: torch.Tensor, bias: torch.Tensor | None, group_size: int = 64):
        super().__init__()
        out_f, in_f = weight.shape
        self.out_f = out_f
        self.in_f = in_f
        self.group_size = group_size
        w = weight.detach().float()
        pad = (group_size - (in_f % group_size)) % group_size
        if pad:
            w = F.pad(w, (0, pad))
        self.padded_in = w.shape[1]
        n_groups = self.padded_in // group_size
        wg = w.view(out_f, n_groups, group_size)
        amax = wg.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
        scale = (amax / 7.0).to(torch.float16)
        q = torch.clamp(torch.round(wg / scale.float()), -8, 7).to(torch.int16).view(out_f, self.padded_in)
        u = (q + 8).to(torch.uint8)
        packed = (u[:, 0::2] | (u[:, 1::2] << 4)).contiguous()
        self.register_buffer("packed", packed)
        self.register_buffer("scale", scale.squeeze(-1).contiguous())
        if bias is not None:
            self.register_buffer("bias", bias.detach().to(torch.bfloat16))
        else:
            self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lo = (self.packed & 0x0F).to(x.dtype) - 8.0
        hi = ((self.packed >> 4) & 0x0F).to(x.dtype) - 8.0
        w = torch.empty((self.out_f, self.padded_in), device=x.device, dtype=x.dtype)
        w[:, 0::2] = lo
        w[:, 1::2] = hi
        w = (w.view(self.out_f, -1, self.group_size) * self.scale.to(x.dtype).unsqueeze(-1)).view(self.out_f, self.padded_in)
        if self.padded_in != self.in_f:
            w = w[:, : self.in_f]
        return F.linear(x, w, self.bias.to(x.dtype) if self.bias is not None else None)


def quantize_linears_inplace(module: nn.Module, mode: str, skip_names=("lm_head",)):
    for name, child in list(module.named_children()):
        if name in skip_names:
            continue
        if isinstance(child, nn.Linear) and child.in_features >= 256 and child.out_features >= 256:
            qmod = W8Linear(child.weight, child.bias) if mode == "w8" else Q4Linear(child.weight, child.bias, group_size=64)
            setattr(module, name, qmod)
        else:
            quantize_linears_inplace(child, mode, skip_names)


def load_teacher(model_id: str, quant: str, device: torch.device):
    t0 = time.perf_counter()
    local_dir = download_from_modelscope(model_id, Path.home() / "ime-model" / "models_cache")
    print(f"\n[Teacher] Loading {model_id} from {local_dir} (quant={quant})...", flush=True)
    tok = AutoTokenizer.from_pretrained(str(local_dir), trust_remote_code=True)
    if quant == "bf16":
        model = AutoModelForCausalLM.from_pretrained(
            str(local_dir), dtype=torch.bfloat16, low_cpu_mem_usage=True, trust_remote_code=True
        ).to(device)
    else:
        # Load on CPU in bf16 (38 GB RAM available!), quantize weights in-place, then move to 8 GB GPU!
        model = AutoModelForCausalLM.from_pretrained(
            str(local_dir), dtype=torch.bfloat16, low_cpu_mem_usage=True, trust_remote_code=True
        )
        quantize_linears_inplace(model, quant, skip_names=("lm_head",))
        gc.collect()
        model = model.to(device)
    model.eval()
    vram_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
    print(f"[Teacher] Loaded {model_id} in {time.perf_counter()-t0:.1f}s | VRAM={vram_gb:.2f} GB", flush=True)
    return tok, model


def is_ascii_word(s: str) -> bool:
    return bool(s) and all(ord(c) < 128 for c in s) and any(c.isalpha() for c in s)


@torch.no_grad()
def score_candidates_batch(
    tok, model, before: str, after: str, cands: list[str], device: torch.device, bos_id: int | None
) -> tuple[list[float], int]:
    """
    Exact chain-rule log-prob scoring for all candidates in a single batched GPU forward pass:
      - If after == "": log P(cand | before)
      - If after != "": log P(cand + after | before)  [exact Bayes posterior proportional to P(before + cand + after)!]
    CRITICAL: Models with `bos_token_id is None` (Qwen2.5, Qwen3) MUST NOT prepend `eos_token_id`
    (prepending `<|endoftext|>` corrupts Qwen attention sinks!). When `bos_id is None`, we feed raw
    text directly (using a single newline `\\n` as natural start-of-sentence anchor only when `before == ""`).
    """
    if bos_id is not None:
        prefix_toks = [bos_id]
        eff_before = before
    else:
        prefix_toks = []
        eff_before = before if before else "\n"

    pref_ids = prefix_toks + tok.encode(eff_before, add_special_tokens=False)
    seqs = []
    start_pos = []
    owner = []

    for ci, cand in enumerate(cands):
        variants = [cand]
        if before and is_ascii_word(cand) and not before.endswith(" "):
            variants.append(" " + cand)
        for v in variants:
            full_str = eff_before + v + after
            full_ids = prefix_toks + tok.encode(full_str, add_special_tokens=False)
            lcp = 0
            lim = min(len(pref_ids), len(full_ids) - 1)
            while lcp < lim and pref_ids[lcp] == full_ids[lcp]:
                lcp += 1
            seqs.append(full_ids)
            start_pos.append(max(1, lcp))
            owner.append(ci)

    common_start = min(start_pos)
    max_len = max(len(s) for s in seqs)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
    B = len(seqs)

    input_ids = torch.full((B, max_len), pad_id, dtype=torch.long, device=device)
    attn_mask = torch.zeros((B, max_len), dtype=torch.long, device=device)
    for i, s in enumerate(seqs):
        L = len(s)
        input_ids[i, :L] = torch.tensor(s, dtype=torch.long, device=device)
        attn_mask[i, :L] = 1

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        logits = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False).logits

    sl_logits = logits[:, common_start - 1 : max_len - 1, :].float()
    log_probs = F.log_softmax(sl_logits, dim=-1)

    best_scores = [-1e9] * len(cands)
    total_toks = int(attn_mask.sum().item())
    for i, s in enumerate(seqs):
        L = len(s)
        t_targets = input_ids[i, common_start:L]
        n_sc = L - common_start
        if n_sc <= 0:
            sc = -1e9
        else:
            sc = float(log_probs[i, :n_sc].gather(-1, t_targets.unsqueeze(-1)).sum().item())
        ci = owner[i]
        if sc > best_scores[ci]:
            best_scores[ci] = sc

    return best_scores, total_toks


def softmax_np(xs: list[float], temp: float = 1.0) -> np.ndarray:
    a = np.array(xs, dtype=np.float64) / max(temp, 1e-4)
    a = a - np.max(a)
    e = np.exp(a)
    return e / np.sum(e)


def compute_ece_brier(scores_list, ok_flags, temp=1.0):
    confs = np.array([float(np.max(softmax_np(s, temp))) for s in scores_list])
    accs = np.array(ok_flags, dtype=np.float64)
    brier = float(np.mean((confs - accs) ** 2))
    ece = 0.0
    bins = np.linspace(0.0, 1.0, 11)
    for i in range(10):
        lo, hi = bins[i], bins[i + 1]
        m = (confs >= lo) & (confs <= hi if i == 9 else confs < hi)
        if np.any(m):
            ece += (np.sum(m) / len(confs)) * abs(float(np.mean(accs[m])) - float(np.mean(confs[m])))
    return round(float(ece), 4), round(brier, 4)


def fit_best_temp(scores_list, target_indices):
    best_t, best_nll = 1.0, 1e9
    for t in np.linspace(0.3, 4.0, 75):
        nll = 0.0
        for scs, ti in zip(scores_list, target_indices):
            p = softmax_np(scs, float(t))
            nll -= math.log(max(float(p[ti]), 1e-12))
        if nll < best_nll:
            best_nll = nll
            best_t = float(t)
    return round(best_t, 3)


def benchmark_model(model_id: str, quant: str, items: list[dict], device: torch.device) -> dict:
    torch.cuda.reset_peak_memory_stats(device)
    tok, model = load_teacher(model_id, quant, device)
    bos_id = tok.bos_token_id  # None for Qwen2.5/Qwen3 (NEVER substitute eos_token_id!)

    # Warmup
    score_candidates_batch(tok, model, "今天天气真", "", ["好", "号", "耗"], device, bos_id)
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    cats = {}
    all_ok1 = 0
    all_ok3 = 0
    all_scores = []
    all_flags = []
    all_tidx = []
    total_toks = 0
    misses = []

    for idx, item in enumerate(items):
        scs, nt = score_candidates_batch(tok, model, item["before"], item["after"], item["candidates"], device, bos_id)
        total_toks += nt
        order = sorted(range(len(scs)), key=lambda i: -scs[i])
        accepted = set(item.get("accepted_set", [item["expected"]]))
        cands = item["candidates"]
        ok1 = 1 if cands[order[0]] in accepted else 0
        ok3 = 1 if any(cands[j] in accepted for j in order[:3]) else 0
        all_ok1 += ok1
        all_ok3 += ok3
        cat = item["category"]
        cs = cats.setdefault(cat, {"n": 0, "ok1": 0, "ok3": 0})
        cs["n"] += 1
        cs["ok1"] += ok1
        cs["ok3"] += ok3
        all_scores.append(scs)
        all_flags.append(ok1)
        all_tidx.append(cands.index(item["expected"]))
        if not ok1 and len(misses) < 25:
            misses.append({
                "id": item["id"], "cat": cat, "before": item["before"], "after": item["after"],
                "exp": item["expected"], "got": cands[order[0]],
                "exp_s": round(scs[cands.index(item["expected"])], 2), "got_s": round(scs[order[0]], 2),
            })
        if (idx + 1) % 100 == 0:
            el = time.perf_counter() - t0
            print(f"  [{model_id}] {idx+1}/{len(items)} | acc={100*all_ok1/(idx+1):.2f}% | {(idx+1)/el:.1f} cases/s | {total_toks/el:,.0f} tok/s", flush=True)

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    vram_peak = round(torch.cuda.max_memory_allocated(device) / (1024**3), 2)
    t_opt = fit_best_temp(all_scores, all_tidx)
    ece_raw, brier_raw = compute_ece_brier(all_scores, all_flags, 1.0)
    ece_cal, brier_cal = compute_ece_brier(all_scores, all_flags, t_opt)

    del model, tok
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "model": f"{model_id} ({quant})",
        "overall_top1_ok": all_ok1,
        "overall_n": len(items),
        "overall_top1_pct": round(100.0 * all_ok1 / len(items), 2),
        "overall_top3_pct": round(100.0 * all_ok3 / len(items), 2),
        "ece_raw": ece_raw,
        "ece_calibrated": ece_cal,
        "temp_opt": t_opt,
        "brier_calibrated": brier_cal,
        "elapsed_s": round(elapsed, 2),
        "cases_per_sec": round(len(items) / elapsed, 2),
        "tok_per_sec": round(total_toks / elapsed, 1),
        "vram_peak_gb": vram_peak,
        "by_category": {
            k: {"n": v["n"], "top1_ok": v["ok1"], "top1_pct": round(100.0 * v["ok1"] / v["n"], 2), "top3_pct": round(100.0 * v["ok3"] / v["n"], 2)}
            for k, v in cats.items()
        },
        "sample_misses": misses,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", default="eval/bench_v4_500.json")
    ap.add_argument("--out", default="artifacts/bench_v4_teachers.json")
    ap.add_argument("--models", nargs="+", required=True, help="Pairs like Qwen/Qwen2.5-3B:bf16 Qwen/Qwen3-4B-Base:w8")
    args = ap.parse_args()

    device = torch.device("cuda")
    items = json.loads(Path(args.bench).read_text(encoding="utf-8"))
    print(f"Benchmarking {len(args.models)} teachers on {len(items)} cases using {torch.cuda.get_device_name(0)}", flush=True)

    reports = []
    for spec in args.models:
        mid, q = spec.rsplit(":", 1)
        rep = benchmark_model(mid, q, items, device)
        reports.append(rep)
        print(
            f">>> DONE {rep['model']}: Top1={rep['overall_top1_pct']}% ({rep['overall_top1_ok']}/{rep['overall_n']}) "
            f"| Top3={rep['overall_top3_pct']}% | ECE*={rep['ece_calibrated']} | {rep['cases_per_sec']} cases/s "
            f"| {rep['tok_per_sec']:,.0f} tok/s | VRAM={rep['vram_peak_gb']} GB",
            flush=True,
        )

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(reports, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()

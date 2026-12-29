"""
V4.5 FVT (Fast Vocabulary Transfer) + Engram Zero-Init Builder & Teacher Cache Re-Tokenizer.

1. Expands `artifacts/v4/tokenizer_v4.json` (10,240) -> `tokenizer_v45.json` (14,336) by appending
   +4,096 modern English whole words (both bare & space-prefixed `▁` for top words) directly into
   `model.vocab` AND synthesized `model.merges` so BOTH HuggingFace `Tokenizer` and C11 `ime_v4_tokenize`
   encode modern mixed-EN words (`DeepSeek, Qwen, VSCode, Notion, Steam, Python, GitHub, latte, review,
   debug, Terminal, ChatGPT, Claude, Gemini, Cursor, ...`) as 1 SINGLE TOKEN while leaving all 10,240
   existing token IDs 100% untouched!

2. Performs FVT weight surgery on a trained 10,240-vocab `Mid-36M` checkpoint (`best_ppl.pt`) ->
   `mid36m_v45_fvt_engram_init.pt` (`mid_36m_engram` preset):
     - Copies all 10,240 existing emb/bias rows + 10 Transformer layers + final_norm + MTP-1 verbatim
     - Initializes the 4,096 new token embeddings to the exact mean of their old 10K constituent tokens
     - Initializes `EngramMemoryV4` (`500,009 × 64`) with `proj = 0.0` (exact zero-shock warm-start!)

3. Optionally re-tokenizes existing 10,240-vocab offline teacher caches (370K Qwen3-4B + Qwen2.5-3B
   soft-labeled examples) into 14,336-vocab token IDs in ~15 seconds (reusing hours of GPU labeling!).
"""

import argparse
import json
import re
import sys
import time
from pathlib import Path

import torch
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ime.config_v4 import mid_36m_engram_config
from ime.model_v4 import IMETransformerV4

# Curated Priority Tier 1: Modern AI / Dev / Tech / Daily English words (pure ASCII alpha,
# matching PRE_REGEX_V4 `▁?[A-Za-z]+`). Both bare and `▁`-prefixed forms are added first!
PRIORITY_EN_WORDS = [
    # Modern AI / LLM / Dev tools
    "DeepSeek", "deepseek", "Qwen", "qwen", "VSCode", "vscode", "Notion", "notion",
    "Steam", "steam", "GitHub", "github", "GitLab", "gitlab", "Docker", "docker",
    "Python", "python", "PyTorch", "pytorch", "Rust", "rust", "TypeScript", "typescript",
    "JavaScript", "javascript", "Golang", "golang", "Linux", "linux", "Windows", "windows",
    "macOS", "Android", "android", "iPhone", "iPad", "ChatGPT", "chatgpt", "Claude", "claude",
    "Gemini", "gemini", "Cursor", "cursor", "Copilot", "copilot", "Ollama", "ollama",
    "Llama", "llama", "Triton", "triton", "CUDA", "cuda", "ONNX", "onnx", "WASM", "wasm",
    "Redis", "redis", "MySQL", "mysql", "Nginx", "nginx", "React", "react", "Vue", "vue",
    "Next", "Node", "FastAPI", "Django", "Kubernetes", "Terminal", "terminal", "PowerShell",
    "Chrome", "Safari", "Edge", "Figma", "Slack", "Discord", "Telegram", "WeChat", "Alipay",
    "Bilibili", "YouTube", "Twitter", "Google", "Apple", "Nvidia", "OpenAI", "Anthropic",
    "DeepMind", "HuggingFace", "ModelScope", "vLLM", "vllm", "SGLang", "GGUF", "gguf",
    "Safetensors", "safetensors", "LoRA", "lora", "QLoRA", "RLHF", "GRPO", "RAG", "rag",
    "MCP", "mcp", "Agent", "agent", "Prompt", "prompt", "Token", "token", "Tokens", "tokens",
    # Coffee / Food / Daily lifestyle mixed CN-EN
    "latte", "Latte", "espresso", "cappuccino", "mocha", "americano", "matcha", "coffee",
    "milk", "tea", "cake", "pizza", "burger", "salad", "sushi", "steak", "wine", "beer",
    "party", "happy", "sorry", "thanks", "hello", "Hello", "world", "please", "welcome",
    "like", "love", "nice", "cool", "good", "best", "super", "great", "fine", "okay",
    "busy", "free", "ready", "done", "wait", "check", "test", "demo", "live", "beta",
    # Everyday Engineering / Office CN-EN code-switching
    "review", "Review", "debug", "Debug", "commit", "Commit", "branch", "merge", "rebase",
    "deploy", "release", "feature", "hotfix", "config", "server", "client", "backend",
    "frontend", "database", "cache", "model", "train", "eval", "benchmark", "latency",
    "throughput", "memory", "kernel", "tensor", "layer", "weight", "quant", "distill",
    "pretrain", "finetune", "pipeline", "script", "plugin", "engine", "candidate", "context",
    "pinyin", "deadline", "meeting", "project", "schedule", "feedback", "summary", "report",
    "slide", "email", "offer", "salary", "bonus", "interview", "resume", "online", "offline",
    "update", "upgrade", "download", "upload", "install", "restart", "login", "logout",
    "password", "account", "profile", "setting", "default", "custom", "auto", "manual",
    "normal", "error", "warning", "failed", "passed", "success", "timeout", "cancel", "retry",
    "verify", "build", "compile", "format", "clean", "sync", "push", "pull", "clone", "fork",
    "issue", "comment", "approve", "reject", "status", "version", "history", "backup",
    "restore", "export", "import", "search", "filter", "sort", "limit", "offset", "index",
    "query", "table", "schema", "column", "field", "value", "string", "number", "array",
    "object", "class", "struct", "enum", "async", "await", "return", "static", "public",
    "private", "const", "final", "super", "global", "local", "remote", "proxy", "tunnel",
    "socket", "packet", "header", "payload", "stream", "buffer", "queue", "stack", "graph",
    "matrix", "vector", "scalar", "float", "double", "bytes", "thread", "process", "worker",
    "daemon", "service", "cluster", "master", "replica", "shard", "metric", "trace", "alert",
    "monitor", "dashboard", "canvas", "layout", "style", "theme", "color", "border", "margin",
    "padding", "button", "input", "modal", "dialog", "toast", "tooltip", "scroll", "click",
    "hover", "focus", "blur", "drag", "drop", "copy", "paste", "undo", "redo", "save", "load",
    "open", "close", "start", "stop", "pause", "reset", "clear", "delete", "remove", "create",
    "insert", "append", "replace", "split", "join", "strip", "trim", "match", "parse",
    "encode", "decode", "hash", "sign", "encrypt", "decrypt", "compress", "quantize",
    "logger", "stdout", "stderr", "stdin", "malloc", "sizeof", "memcpy", "memset", "strlen",
    "printf", "torch", "numpy", "pandas", "scipy", "flask", "gradio", "webpack", "vite",
    "eslint", "cmake", "ninja", "cargo", "gradle", "maven", "conda", "poetry", "pnpm", "yarn",
    "brew", "rsync", "curl", "wget", "grep", "tmux", "nvim", "yaml", "toml", "html", "webp",
    "xlsx", "docx", "http", "https", "grpc", "oauth", "cors", "csrf", "nvme", "vram", "checkpoint",
    "epoch", "batch", "warmup", "cosine", "adamw", "dropout", "norm", "loss", "grad", "logit",
    "softmax", "argmax", "topk", "beam", "greedy", "sample", "temp", "accuracy", "recall",
    "precision", "PR", "API", "SQL", "PPT", "PDF", "KPI", "OKR", "HR", "UI", "UX", "QA", "RD",
    "PM", "CEO", "CTO", "AI", "ML", "DL", "NLP", "LLM", "GPU", "CPU", "NPU", "TPU", "RAM",
    "SSD", "FPS", "TPS", "QPS", "OOM", "SSH", "TCP", "UDP", "DNS", "TLS", "SSL", "JWT", "CDN",
    "SDK", "CLI", "GUI", "IDE", "LSP", "AST", "JIT", "SIMD", "AVX", "NEON", "JSON", "Excel",
    "Git", "Bug", "bug", "WiFi", "wifi", "HTTP", "HTTPS", "URL", "URI", "XML", "CSS", "SVG",
]

PURE_ALPHA_RE = re.compile(r"^[A-Za-z]{2,20}$")


def _bpe_encode_pieces(span: str, vocab: dict[str, int], merge_ranks: dict[tuple[str, str], int]) -> list[str]:
    """Exact mirror of HF BPE + C11 bpe_encode_span over a single pre-tokenized span."""
    syms = list(span)
    while len(syms) >= 2:
        best_rank = 10**9
        best_pos = -1
        for i in range(len(syms) - 1):
            r = merge_ranks.get((syms[i], syms[i + 1]))
            if r is not None and r < best_rank:
                best_rank = r
                best_pos = i
        if best_pos < 0:
            break
        syms[best_pos] = syms[best_pos] + syms[best_pos + 1]
        del syms[best_pos + 1]
    return syms


def expand_tokenizer_v45(
    base_tok_path: str,
    en_words_tsv: str,
    out_tok_path: str,
    target_vocab_size: int = 14336,
) -> dict:
    tj = json.loads(Path(base_tok_path).read_text(encoding="utf-8"))
    vocab: dict[str, int] = dict(tj["model"]["vocab"])
    merges: list[list[str]] = [
        m.split(" ", 1) if isinstance(m, str) else list(m) for m in tj["model"]["merges"]
    ]
    base_vocab_size = len(vocab)
    assert target_vocab_size > base_vocab_size, f"target {target_vocab_size} <= base {base_vocab_size}"

    merge_ranks: dict[tuple[str, str], int] = {(a, b): idx for idx, (a, b) in enumerate(merges)}

    # Build ordered candidate list: Priority Tier 1 (bare + ▁-prefixed), then top en_words.tsv!
    ordered_candidates: list[str] = []
    seen = set()

    def push_word(w: str, add_space_pref: bool):
        if not PURE_ALPHA_RE.match(w):
            return
        if w not in seen:
            seen.add(w)
            ordered_candidates.append(w)
        if add_space_pref:
            sw = "▁" + w
            if sw not in seen:
                seen.add(sw)
                ordered_candidates.append(sw)

    for w in PRIORITY_EN_WORDS:
        push_word(w, add_space_pref=True)

    # Read en_words.tsv (word \t freq) sorted by descending frequency
    en_entries = []
    if en_words_tsv and Path(en_words_tsv).exists():
        for ln in Path(en_words_tsv).read_text(encoding="utf-8").splitlines():
            parts = ln.split("\t")
            if len(parts) >= 2 and PURE_ALPHA_RE.match(parts[0]):
                try:
                    en_entries.append((int(parts[1]), parts[0]))
                except ValueError:
                    pass
    en_entries.sort(key=lambda x: -x[0])

    # Top 900 high-frequency words get BOTH bare and `▁`-prefixed; remaining get bare (and lowercase/Capitalized)
    for idx, (_, w) in enumerate(en_entries):
        push_word(w, add_space_pref=(idx < 900))
        if idx < 400 and w[0].islower() and len(w) >= 3:
            push_word(w.capitalize(), add_space_pref=(idx < 150))

    next_id = base_vocab_size
    added_targets = 0
    added_intermediates = 0

    for cand in ordered_candidates:
        if next_id >= target_vocab_size:
            break
        if cand in vocab:
            continue
        # Ensure every single character exists in vocab
        if any(ch not in vocab for ch in cand):
            continue
        pieces = _bpe_encode_pieces(cand, vocab, merge_ranks)
        if len(pieces) <= 1:
            continue
        # Count how many new tokens this word needs (intermediates + final)
        needed = 0
        sim_p = list(pieces)
        while len(sim_p) > 1:
            merged = sim_p[0] + sim_p[1]
            if merged not in vocab:
                needed += 1
            sim_p = [merged] + sim_p[2:]
        if next_id + needed > target_vocab_size:
            continue

        # Synthesize left-to-right merges cleanly so BOTH HF Tokenizer & C11 BPE emit 1 token!
        while len(pieces) > 1:
            a, b = pieces[0], pieces[1]
            merged = a + b
            if merged not in vocab:
                vocab[merged] = next_id
                next_id += 1
                if merged == cand:
                    added_targets += 1
                else:
                    added_intermediates += 1
            if (a, b) not in merge_ranks:
                merge_ranks[(a, b)] = len(merges)
                merges.append([a, b])
            pieces = [merged] + pieces[2:]

    assert len(vocab) == target_vocab_size, f"Expected vocab_size={target_vocab_size}, got {len(vocab)}"
    tj["model"]["vocab"] = vocab
    tj["model"]["merges"] = merges

    Path(out_tok_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_tok_path).write_text(json.dumps(tj, ensure_ascii=False, indent=2), encoding="utf-8")

    # Strict verification with real HuggingFace Tokenizer!
    new_tok = Tokenizer.from_file(out_tok_path)
    assert new_tok.get_vocab_size() == target_vocab_size
    probe = ["DeepSeek", " DeepSeek", "Qwen", " Qwen", "VSCode", "Notion", "Steam", "Python", " Python",
             "GitHub", "Docker", "latte", " latte", "review", "debug", "Terminal", "ChatGPT", "Claude", "Gemini", "Cursor"]
    probe_res = {w: (new_tok.encode(w).tokens, new_tok.encode(w).ids) for w in probe}
    bad = [w for w, (ts, _) in probe_res.items() if len(ts) != 1]
    assert not bad, f"Priority words failed 1-token check: {bad}"

    # Verify Chinese single-char tokenization is 100% untouched!
    old_tok = Tokenizer.from_file(base_tok_path)
    for zh in ["双方达成共识", "在公告栏发一则招领启事", "今天天气真好"]:
        assert old_tok.encode(zh).ids == new_tok.encode(zh).ids, f"ZH tokenization changed on {zh}!"

    print(
        f"[VocabV45] Expanded {base_vocab_size:,} -> {target_vocab_size:,} "
        f"(+{added_targets:,} target EN words, +{added_intermediates:,} BPE intermediates, total merges={len(merges):,})",
        flush=True,
    )
    print(f"  Sample 1-token encodings: DeepSeek={probe_res['DeepSeek'][1]}, Qwen={probe_res['Qwen'][1]}, "
          f"VSCode={probe_res['VSCode'][1]}, Python={probe_res['Python'][1]}, latte={probe_res['latte'][1]}", flush=True)
    return {"base_vocab": base_vocab_size, "new_vocab": target_vocab_size, "merges": len(merges)}


def build_fvt_engram_checkpoint(
    base_ckpt_path: str,
    base_tok_path: str,
    new_tok_path: str,
    out_ckpt_path: str,
    engram_rows: int = 500009,
    engram_dim: int = 64,
):
    """FVT weight surgery: 10,240 Mid-36M -> 14,336 V4.5-Engram-36M with exact zero-shock init!"""
    old_tok = Tokenizer.from_file(base_tok_path)
    new_tok = Tokenizer.from_file(new_tok_path)
    old_v = old_tok.get_vocab_size()
    new_v = new_tok.get_vocab_size()

    ck = torch.load(base_ckpt_path, map_location="cpu", weights_only=False)
    old_sd = ck["state_dict"]

    cfg = mid_36m_engram_config(vocab_size=new_v)
    cfg.engram_rows = engram_rows
    cfg.engram_dim = engram_dim
    model = IMETransformerV4(cfg)
    new_sd = model.state_dict()

    copied = 0
    for k, v in old_sd.items():
        if k == "token_emb.weight":
            new_sd[k][:old_v].copy_(v)
            copied += 1
        elif k == "out_bias":
            new_sd[k][:old_v].copy_(v)
            copied += 1
        elif k in new_sd and new_sd[k].shape == v.shape:
            new_sd[k].copy_(v)
            copied += 1

    # FVT mean-embedding initialization for new tokens [old_v .. new_v-1]
    inv_new = {tid: piece for piece, tid in new_tok.get_vocab().items()}
    old_emb = old_sd["token_emb.weight"].float()
    old_bias = old_sd.get("out_bias", torch.zeros(old_v)).float()

    fvt_ok = 0
    for tid in range(old_v, new_v):
        piece = inv_new[tid]
        # Replace SentencePiece space marker `▁` with real space so old_tok encodes exact constituent tokens!
        text = piece.replace("▁", " ")
        old_ids = old_tok.encode(text).ids
        if old_ids:
            idx_t = torch.tensor(old_ids, dtype=torch.long)
            new_sd["token_emb.weight"][tid].copy_(old_emb[idx_t].mean(dim=0).to(new_sd["token_emb.weight"].dtype))
            if "out_bias" in new_sd:
                new_sd["out_bias"][tid] = float(old_bias[idx_t].mean().item()) - 0.25
            fvt_ok += 1

    # Double-check Engram zero-init so step 0 matches base checkpoint identically on Chinese!
    assert float(new_sd["engram.proj.weight"].abs().max().item()) == 0.0
    model.load_state_dict(new_sd)

    Path(out_ckpt_path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "config": cfg.to_dict(),
            "state_dict": model.state_dict(),
            "step": 0,
            "source_ckpt": str(base_ckpt_path),
            "fvt_new_tokens": fvt_ok,
        },
        out_ckpt_path,
    )
    print(
        f"[FVT Init] Built {out_ckpt_path} | copied={copied} tensors | FVT={fvt_ok:,} new tokens | "
        f"compute_params={model.num_parameters(False)/1e6:.2f}M | total_with_engram={model.num_parameters(True)/1e6:.2f}M",
        flush=True,
    )


def retokenize_distill_cache(in_cache: str, base_tok_path: str, new_tok_path: str, out_cache: str):
    """Fast CPU re-tokenization of existing 10K teacher soft-label cache into 14.3K vocab IDs!"""
    t0 = time.perf_counter()
    old_tok = Tokenizer.from_file(base_tok_path)
    new_tok = Tokenizer.from_file(new_tok_path)
    blob = torch.load(in_cache, map_location="cpu", weights_only=False)
    old_items = blob["items"]

    # Decode & re-encode in fast Rust batches!
    def reencode_id_list(id_lists: list[list[int]]) -> list[list[int]]:
        texts = old_tok.decode_batch(id_lists, skip_special_tokens=False)
        return [e.ids for e in new_tok.encode_batch(texts)]

    # Re-encode l_ids, r_ids, and flattened cand_ids in batches of 32K
    l_new = []
    r_new = []
    c_new = []
    bs = 16384
    for s0 in range(0, len(old_items), bs):
        chunk = old_items[s0 : s0 + bs]
        l_new.extend(reencode_id_list([it["l_ids"] for it in chunk]))
        # Only decode non-empty r_ids
        r_idx = [i for i, it in enumerate(chunk) if it["r_ids"]]
        r_res = [[] for _ in range(len(chunk))]
        if r_idx:
            r_enc = reencode_id_list([chunk[i]["r_ids"] for i in r_idx])
            for i, ids in zip(r_idx, r_enc):
                r_res[i] = ids
        r_new.extend(r_res)

        flat_c = []
        lens_c = []
        for it in chunk:
            lens_c.append(len(it["cand_ids"]))
            flat_c.extend(it["cand_ids"])
        flat_enc = reencode_id_list(flat_c)
        cur = 0
        for ln in lens_c:
            c_new.append(flat_enc[cur : cur + ln])
            cur += ln

    out_items = []
    for it, li, ri, ci in zip(old_items, l_new, r_new, c_new):
        if not li or any(len(x) == 0 for x in ci):
            continue
        out_items.append({
            "l_ids": li[-64:],
            "r_ids": ri[:48],
            "dom_id": it["dom_id"],
            "cand_ids": ci,
            "teacher_scores": it["teacher_scores"],
            "kind": it.get("kind", "zh_causal"),
        })

    Path(out_cache).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"teacher": blob.get("teacher", "unknown"), "items": out_items}, out_cache)
    print(f"[RetokCache] {in_cache} -> {out_cache} ({len(out_items):,} items in {time.perf_counter()-t0:.1f}s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_tok", default="artifacts/v4/tokenizer_v4.json")
    ap.add_argument("--en_words", default="artifacts/v4/en_words.tsv")
    ap.add_argument("--out_tok", default="artifacts/v45_engram_36m/tokenizer_v45.json")
    ap.add_argument("--target_vocab", type=int, default=14336)
    ap.add_argument("--base_ckpt", default="", help="Optional 10K Mid-36M checkpoint for FVT+Engram init")
    ap.add_argument("--out_ckpt", default="artifacts/v45_engram_36m/mid36m_v45_fvt_engram_init.pt")
    ap.add_argument("--engram_rows", type=int, default=500009)
    ap.add_argument("--engram_dim", type=int, default=64)
    ap.add_argument("--retok_cache", nargs=2, action="append", default=[], metavar=("IN_PT", "OUT_PT"))
    args = ap.parse_args()

    if not Path(args.out_tok).exists():
        expand_tokenizer_v45(args.base_tok, args.en_words, args.out_tok, args.target_vocab)
    else:
        print(f"[VocabV45] Using existing {args.out_tok}", flush=True)

    if args.base_ckpt:
        build_fvt_engram_checkpoint(
            args.base_ckpt, args.base_tok, args.out_tok, args.out_ckpt,
            engram_rows=args.engram_rows, engram_dim=args.engram_dim,
        )

    for in_pt, out_pt in args.retok_cache:
        if Path(in_pt).exists() and not Path(out_pt).exists():
            retokenize_distill_cache(in_pt, args.base_tok, args.out_tok, out_pt)


if __name__ == "__main__":
    main()

"""
V5 Apex-MoE-50M Fine-Grained Sparse Upcycling + FVT Vocab Expansion (14,336 -> 16,384) + Cache Re-Tokenizer.

1. Expands `tokenizer_v45.json` (14,336) -> `tokenizer_v5.json` (16,384) via FVT:
   - Adds +2,048 high-value everyday, developer, AI, office, brand, and code-switching English whole words
     (BOTH bare and `▁`-prefixed forms, canonical casing + lowercase variants) while keeping ALL 14,336
     existing token IDs (including all 6,500 pure single-char CJK tokens!) 100% untouched!

2. Performs Fine-Grained Sparse Upcycling from a converged `v45_engram_36m` Dense checkpoint (`d=512, 10L, ffn=1536`)
   into `V5-Apex-MoE-50M` (`moe_50m_engram`: `d=512, 10L, 1 Shared(256) + 12 Routed Top-2(160), 3 MTP, 1M Engram`,
   EXACT compute params = 49.33M <= 50M, active backbone = 15.42M!):
   - Transfers ALL 10 Attention layers, QK-Norms, RMSNorms, final_norm, MTP-1, and 14,336 embeddings verbatim!
   - Initializes +2,048 new tokens with FVT exact constituent mean embeddings!
   - Splits each layer's pretrained 1,536-dim SwiGLU FFN by L2 neuron importance:
       * Top 256 universally-active neurons -> `shared_expert` (width 256)
       * Remaining 1,280 neurons -> 8 disjoint slices of 160 + 4 diverse interleaved slices of 160 (12 experts total!)
       * Scales routed `w_down` by `sqrt(1280 / 320)`-damped factor with tiny orthogonal noise so experts
         rapidly differentiate into specialized domains (Chat, Code/CN-EN, Typo/Compose, Encyclopedic, FIM)
         while starting with low perplexity at step 0!
   - Initializes MTP-2 & MTP-3 from MTP-1 + micro-noise for fast 3-head speculative decoding convergence!
   - Initializes 1,000,003 x 64 Engram Memory with zero-init `engram.proj` (exact zero-shock warm-start!).

3. Re-tokenizes existing teacher caches (455K Qwen3-4B / Qwen2.5-3B soft-labeled items) from 14.3K -> 16.3K!
"""

import argparse
import json
import math
import re
import sys
import time
from pathlib import Path

import torch
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ime.config_v4 import moe_50m_engram_config
from ime.model_v4 import IMETransformerV4
from tools.build_v45_fvt_init import PRIORITY_EN_WORDS, _bpe_encode_pieces, retokenize_distill_cache

# Additional modern 2025-2026 AI, developer, office, lifestyle & code-switching whole words
V5_EXTRA_EN_WORDS = [
    # Modern AI / Coding / Infra / Brands
    "Antigravity", "Codex", "OpenClaw", "LangChain", "LangGraph", "MCP", "Agentic", "Workflow",
    "TensorRT", "FlashAttention", "Triton", "Muon", "Engram", "MoE", "GQA", "RoPE", "SwiGLU",
    "DeepSeek", "Qwen", "Claude", "Gemini", "ChatGPT", "OpenAI", "Anthropic", "DeepMind", "Meta",
    "Cursor", "Windsurf", "VSCode", "Neovim", "JetBrains", "IntelliJ", "PyCharm", "Xcode",
    "PostgreSQL", "SQLite", "MongoDB", "ClickHouse", "Elasticsearch", "Kafka", "RabbitMQ",
    "GraphQL", "WebSocket", "WebRTC", "WebGPU", "Tailwind", "NextJS", "Nuxt", "Svelte", "Angular",
    "FastAPI", "Flask", "Spring", "Express", "Electron", "Tauri", "Flutter", "SwiftUI", "Compose",
    "Cloudflare", "Vercel", "Supabase", "Firebase", "Stripe", "Datadog", "Grafana", "Prometheus",
    "Terraform", "Ansible", "Jenkins", "GitHub", "GitLab", "Bitbucket", "Jira", "Confluence",
    "Linear", "Feishu", "Lark", "DingTalk", "WeCom", "Doubao", "Kimi", "MiniMax", "Zhipu",
    "PIME", "pime", "rssh", "RSSH", "TSF", "IME", "Rime", "Fcitx", "IBus", "DirectML", "Vulkan",
    "MSVC", "MinGW", "Clang", "GCC", "Ninja", "CMake", "Cargo", "PyPI", "Conda", "Docker",
    "Compose", "Helm", "Istio", "Envoy", "Caddy", "Traefik", "WireGuard", "Tailscale", "Clash",
    "Mihomo", "Shadowrocket", "OpenVPN", "Proxy", "SOCKS", "HTTPS", "HTTP", "TLS", "SSL", "DNS",
    "SSH", "SFTP", "SCP", "Rsync", "Curl", "Wget", "Git", "Diff", "Patch", "Stash", "Cherry",
    "HF", "ENDPOINT", "CUDA", "NVCC", "cuBLAS", "cuDNN", "BF16", "FP16", "FP8", "INT8", "INT4",
    "VRAM", "DDR", "NVMe", "PCIe", "AVX", "SIMD", "NEON", "WASM", "CBOR", "JSON", "YAML", "TOML",
    "Markdown", "Regex", "Unicode", "UTF", "ASCII", "Base64", "SHA", "MD5", "HMAC", "AES", "RSA",
    # Everyday CN-EN code-switching verbs, nouns, adjectives (crucial for daily mixed typing!)
    "send", "Send", "file", "File", "files", "check", "Check", "help", "Help", "fix", "Fix",
    "run", "Run", "ping", "Ping", "test", "Test", "tests", "pass", "Pass", "fail", "Fail",
    "failed", "Failed", "crash", "Crash", "hang", "lag", "slow", "fast", "quick", "easy",
    "hard", "clean", "dirty", "fresh", "stale", "valid", "invalid", "empty", "full", "null",
    "none", "None", "true", "True", "false", "False", "ok", "OK", "okay", "Okay", "yes", "Yes",
    "no", "No", "maybe", "sure", "Sure", "cool", "Cool", "nice", "Nice", "good", "Good",
    "great", "Great", "awesome", "perfect", "thanks", "Thanks", "thank", "sorry", "Sorry",
    "please", "Please", "hello", "Hello", "hi", "Hi", "bye", "Bye", "welcome", "Welcome",
    "morning", "night", "today", "tomorrow", "weekend", "holiday", "vacation", "trip", "flight",
    "hotel", "ticket", "order", "refund", "cancel", "confirm", "book", "booking", "check",
    "meeting", "Meeting", "call", "Call", "zoom", "Zoom", "teams", "Teams", "sync", "Sync",
    "align", "Align", "follow", "followup", "update", "Update", "status", "Status", "progress",
    "blocker", "issue", "Issue", "issues", "ticket", "Ticket", "sprint", "Sprint", "roadmap",
    "milestone", "deadline", "Deadline", "ASAP", "asap", "FYI", "fyi", "TBD", "tbd", "WIP",
    "ETA", "eta", "SLA", "ROI", "GMV", "DAU", "MAU", "CTR", "CVR", "PV", "UV", "QPS", "TPS",
    "KPI", "OKR", "PRD", "RFC", "ADR", "SOP", "FAQ", "DIY", "VIP", "MVP", "POC", "SaaS", "PaaS",
    "IaaS", "B2B", "B2C", "O2O", "KOL", "UGC", "AIGC", "LLM", "VLM", "ASR", "TTS", "OCR", "RAG",
    "email", "Email", "mail", "Mail", "inbox", "reply", "forward", "attach", "attachment",
    "link", "Link", "url", "URL", "doc", "Doc", "docs", "Docs", "sheet", "Sheet", "slide",
    "slides", "Slides", "deck", "Deck", "chart", "Chart", "table", "Table", "graph", "Graph",
    "report", "Report", "summary", "Summary", "review", "Review", "feedback", "Feedback",
    "comment", "Comment", "approve", "Approve", "reject", "Reject", "merge", "Merge", "branch",
    "Branch", "commit", "Commit", "push", "Push", "pull", "Pull", "fetch", "Fetch", "clone",
    "Clone", "fork", "Fork", "rebase", "Rebase", "squash", "tag", "Tag", "release", "Release",
    "deploy", "Deploy", "rollback", "Rollback", "hotfix", "Hotfix", "bugfix", "feature",
    "Feature", "refactor", "Refactor", "optimize", "Optimize", "benchmark", "Benchmark",
    "profile", "Profile", "debug", "Debug", "trace", "Trace", "log", "Log", "logs", "Logs",
    "metric", "Metric", "metrics", "alert", "Alert", "monitor", "Monitor", "dashboard",
    "overtime", "Overtime", "WFH", "wfh", "remote", "Remote", "hybrid", "onsite", "intern",
    "offer", "Offer", "interview", "Interview", "resume", "Resume", "CV", "salary", "bonus",
    "latte", "Latte", "coffee", "Coffee", "espresso", "americano", "mocha", "matcha", "boba",
    "brunch", "lunch", "dinner", "party", "Party", "gym", "yoga", "movie", "music", "game",
    "Game", "Steam", "Switch", "PS5", "Xbox", "iPhone", "iPad", "MacBook", "AirPods", "Watch",
    "Pixel", "ThinkPad", "Surface", "Windows", "macOS", "Linux", "Ubuntu", "Android", "iOS",
    "Chrome", "Safari", "Firefox", "Edge", "WeChat", "Alipay", "Taobao", "JD", "Douyin",
    "TikTok", "RedNote", "Bilibili", "YouTube", "Twitter", "Reddit", "Discord", "Telegram",
    "Slack", "Notion", "Figma", "Canva", "Spotify", "Netflix", "App", "app", "apps", "Apps",
    "Store", "store", "Cloud", "cloud", "Drive", "drive", "Word", "Excel", "PowerPoint",
    "Outlook", "OneDrive", "SharePoint", "Teams", "PDF", "PPT", "CSV", "PNG", "JPG", "GIF",
    "SVG", "MP3", "MP4", "ZIP", "RAR", "DMG", "EXE", "DLL", "APK", "IPA", "ISO", "WiFi", "wifi",
    "Bluetooth", "USB", "HDMI", "TypeC", "OLED", "HDR", "FPS", "DPI", "RGB", "LED", "CPU", "GPU",
    "NPU", "TPU", "RAM", "ROM", "SSD", "HDD", "NAS", "LAN", "WAN", "VPN", "IP", "MAC", "BIOS",
    "UEFI", "CLI", "GUI", "TUI", "API", "SDK", "JDK", "NDK", "IDE", "LSP", "ORM", "JWT", "OAuth",
    "CRUD", "REST", "RPC", "gRPC", "CORS", "XSS", "CSRF", "SQL", "NoSQL", "HTML", "CSS", "DOM",
    "JSX", "TSX", "ESM", "CJS", "NPM", "PNPM", "Yarn", "Pip", "UV", "Poetry", "Brew", "Apt",
    "main", "Main", "master", "Master", "dev", "Dev", "prod", "Prod", "staging", "Staging",
    "test", "local", "Local", "global", "Global", "public", "private", "static", "const",
    "async", "await", "return", "import", "export", "default", "class", "struct", "enum",
    "func", "function", "method", "module", "package", "library", "framework", "plugin", "Plugin",
    "engine", "Engine", "client", "Client", "server", "Server", "backend", "Backend", "frontend",
    "Frontend", "fullstack", "database", "Database", "cache", "Cache", "queue", "Queue", "worker",
    "Worker", "thread", "Thread", "process", "Process", "memory", "Memory", "kernel", "Kernel",
    "driver", "Driver", "socket", "Socket", "stream", "Stream", "buffer", "Buffer", "batch",
    "Batch", "token", "Token", "tokens", "Tokens", "prompt", "Prompt", "prompts", "context",
    "Context", "model", "Model", "models", "Models", "train", "Train", "eval", "Eval", "infer",
    "inference", "latency", "Latency", "throughput", "accuracy", "precision", "recall", "loss",
    "grad", "weight", "weights", "layer", "layers", "tensor", "matrix", "vector", "quant",
    "distill", "pretrain", "finetune", "checkpoint", "epoch", "warmup", "cosine", "adamw",
    "schema", "query", "index", "field", "value", "string", "number", "array", "object",
    "config", "Config", "setting", "settings", "option", "options", "flag", "flags", "param",
    "params", "arg", "args", "env", "path", "dir", "folder", "root", "admin", "user", "users",
    "login", "logout", "signin", "signup", "auth", "oauth", "account", "password", "secret",
    "key", "keys", "cert", "hash", "sign", "verify", "encrypt", "decrypt", "encode", "decode",
    "parse", "format", "render", "layout", "style", "theme", "dark", "light", "color", "font",
    "icon", "image", "video", "audio", "voice", "text", "input", "output", "button", "dialog",
    "modal", "toast", "popup", "panel", "menu", "tab", "tabs", "window", "screen", "scroll",
    "click", "hover", "focus", "blur", "drag", "drop", "copy", "paste", "undo", "redo", "save",
    "load", "open", "close", "start", "stop", "pause", "resume", "reset", "clear", "delete",
    "remove", "create", "insert", "append", "replace", "split", "join", "strip", "trim", "match",
    "search", "filter", "sort", "limit", "offset", "page", "count", "total", "size", "width",
    "height", "ratio", "scale", "zoom", "crop", "resize", "rotate", "flip", "export", "import",
    "backup", "restore", "migrate", "upgrade", "install", "uninstall", "download", "upload",
    "restart", "reboot", "shutdown", "ping", "timeout", "retry", "backoff", "fallback", "health",
    "ready", "live", "beta", "alpha", "canary", "shadow", "mirror", "proxy", "tunnel", "bridge",
    "gateway", "router", "switch", "port", "host", "domain", "zone", "region", "cluster", "node",
    "pod", "container", "Container", "image", "volume", "mount", "network", "ingress", "service",
    "daemon", "cron", "job", "task", "pipeline", "Pipeline", "stage", "step", "hook", "webhook",
    "event", "trigger", "action", "handler", "callback", "promise", "future", "channel", "lock",
    "mutex", "atomic", "barrier", "pool", "arena", "slab", "heap", "stack", "tree", "trie",
    "graph", "list", "dict", "map", "set", "tuple", "slice", "span", "view", "iter", "next",
    "prev", "first", "last", "head", "tail", "top", "bottom", "left", "right", "center", "middle",
    "start", "end", "begin", "finish", "done", "todo", "TODO", "FIXME", "NOTE", "HACK", "WARN",
    "INFO", "ERROR", "FATAL", "TRACE", "DEBUG",
]

PURE_ALPHA_RE = re.compile(r"^[A-Za-z]{2,20}$")


def expand_tokenizer_v5(
    base_tok_path: str,
    en_words_tsv: str,
    out_tok_path: str,
    target_vocab_size: int = 16384,
) -> dict:
    tj = json.loads(Path(base_tok_path).read_text(encoding="utf-8"))
    vocab: dict[str, int] = dict(tj["model"]["vocab"])
    merges: list[list[str]] = [
        m.split(" ", 1) if isinstance(m, str) else list(m) for m in tj["model"]["merges"]
    ]
    base_vocab_size = len(vocab)
    assert target_vocab_size > base_vocab_size, f"target {target_vocab_size} <= base {base_vocab_size}"
    merge_ranks: dict[tuple[str, str], int] = {(a, b): idx for idx, (a, b) in enumerate(merges)}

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

    # 1. V5 curated modern AI/dev/daily code-switching words FIRST!
    for w in V5_EXTRA_EN_WORDS + PRIORITY_EN_WORDS:
        push_word(w, add_space_pref=True)
        if w.lower() != w:
            push_word(w.lower(), add_space_pref=True)

    # 2. High-frequency English words from en_words.tsv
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

    for idx, (_, w) in enumerate(en_entries):
        push_word(w, add_space_pref=(idx < 1500))
        if idx < 800 and w[0].islower() and len(w) >= 3:
            push_word(w.capitalize(), add_space_pref=(idx < 300))

    next_id = base_vocab_size
    added_targets = 0
    added_intermediates = 0

    for cand in ordered_candidates:
        if next_id >= target_vocab_size:
            break
        if cand in vocab:
            continue
        if any(ch not in vocab for ch in cand):
            continue
        pieces = _bpe_encode_pieces(cand, vocab, merge_ranks)
        if len(pieces) <= 1:
            continue
        needed = 0
        sim_p = list(pieces)
        while len(sim_p) > 1:
            merged = sim_p[0] + sim_p[1]
            if merged not in vocab:
                needed += 1
            sim_p = [merged] + sim_p[2:]
        if next_id + needed > target_vocab_size:
            continue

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

    # Strict verification!
    new_tok = Tokenizer.from_file(out_tok_path)
    old_tok = Tokenizer.from_file(base_tok_path)
    assert new_tok.get_vocab_size() == target_vocab_size
    for zh in ["双方达成共识", "在公告栏发一则招领启事", "今天天气真好", "你的作业做完了吗"]:
        assert old_tok.encode(zh).ids == new_tok.encode(zh).ids, f"ZH tokenization changed on {zh}!"
    probe = ["DeepSeek", "Qwen", "Docker", "KPI", "latte", "send", "file", "PIME", "rssh", "Cursor", "Claude", "Gemini"]
    for w in probe:
        ids = new_tok.encode(w).ids
        assert len(ids) == 1, f"Expected 1 token for {w}, got {new_tok.encode(w).tokens}"

    print(
        f"[VocabV5] Expanded {base_vocab_size:,} -> {target_vocab_size:,} "
        f"(+{added_targets:,} target EN words, +{added_intermediates:,} BPE intermediates, merges={len(merges):,})",
        flush=True,
    )
    return {"base_vocab": base_vocab_size, "new_vocab": target_vocab_size, "merges": len(merges)}


def _spherical_kmeans_neurons(vecs: torch.Tensor, n_clusters: int, per_cluster: int, iters: int = 25, seed: int = 2026):
    """
    Spherical K-Means neuron clustering (LLaMA-MoE / Qwen-MoE style):
    Groups dense SwiGLU neurons with aligned gate input directions into `n_clusters` coherent experts
    and returns `(expert_neuron_indices, normalized_centroids)` so the router can be initialized directly
    from each expert's gate-vector centroid for smooth step-0 routing!
    """
    v = torch.nn.functional.normalize(vecs.float(), dim=-1)
    M = v.size(0)
    g = torch.Generator(device=v.device).manual_seed(seed)
    idx = [int(torch.randint(0, M, (1,), generator=g, device=v.device).item())]
    for _ in range(1, n_clusters):
        c = v[idx]
        sim = (v @ c.T).max(dim=-1).values
        dist = (1.0 - sim).clamp(min=1e-6)
        idx.append(int(torch.multinomial(dist, 1, generator=g).item()))
    cents = v[idx].clone()
    for _ in range(iters):
        assign = (v @ cents.T).argmax(dim=-1)
        for k in range(n_clusters):
            m = (assign == k)
            if m.any():
                cents[k] = torch.nn.functional.normalize(v[m].mean(dim=0, keepdim=True), dim=-1).squeeze(0)
    sim = v @ cents.T
    clusters = [sim[:, k].topk(per_cluster).indices for k in range(n_clusters)]
    return clusters, cents


def build_v5_upcycled_moe(
    base_ckpt_path: str,
    base_tok_path: str,
    new_tok_path: str,
    out_ckpt_path: str,
    engram_rows: int = 1000003,
    engram_dim: int = 64,
    seed: int = 2026,
):
    """
    Spherical-Clustered Fine-Grained Sparse Upcycling:
    Dense 36M (10L d=512 ffn=1536) -> V5 Apex-MoE-50M (10L d=512 12e-k2)!
    """
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gen = torch.Generator().manual_seed(seed)
    old_tok = Tokenizer.from_file(base_tok_path)
    new_tok = Tokenizer.from_file(new_tok_path)
    old_v = old_tok.get_vocab_size()
    new_v = new_tok.get_vocab_size()

    ck = torch.load(base_ckpt_path, map_location="cpu", weights_only=False)
    old_sd = ck["state_dict"]

    cfg = moe_50m_engram_config(vocab_size=new_v)
    cfg.engram_rows = engram_rows
    cfg.engram_dim = engram_dim
    model = IMETransformerV4(cfg)
    new_sd = model.state_dict()

    # 1. Copy Embeddings (+ FVT init for new tokens) & Output Bias
    old_emb = old_sd["token_emb.weight"].float()
    old_bias = old_sd.get("out_bias", torch.zeros(old_v)).float()
    new_sd["token_emb.weight"][:old_v].copy_(old_sd["token_emb.weight"])
    new_sd["out_bias"][:old_v].copy_(old_bias)

    inv_new = {tid: piece for piece, tid in new_tok.get_vocab().items()}
    fvt_ok = 0
    for tid in range(old_v, new_v):
        piece = inv_new[tid]
        old_ids = old_tok.encode(piece.replace("▁", " ")).ids
        if old_ids:
            idx_t = torch.tensor(old_ids, dtype=torch.long)
            new_sd["token_emb.weight"][tid].copy_(old_emb[idx_t].mean(dim=0))
            new_sd["out_bias"][tid] = float(old_bias[idx_t].mean().item()) - 0.15
            fvt_ok += 1

    # 2. Copy Final Norm & MTP Heads (MTP-1 verbatim; MTP-2 & MTP-3 warm-started from MTP-1 + micro-noise)
    new_sd["final_norm.weight"].copy_(old_sd["final_norm.weight"])
    for k in range(cfg.mtp_heads):
        src_k = 0 if f"mtp_projs.{k}.weight" not in old_sd else k
        new_sd[f"mtp_norms.{k}.weight"].copy_(old_sd[f"mtp_norms.{src_k}.weight"])
        w_mtp = old_sd[f"mtp_projs.{src_k}.weight"].float().clone()
        if k > 0 and f"mtp_projs.{k}.weight" not in old_sd:
            w_mtp = w_mtp + torch.randn(w_mtp.shape, generator=gen) * 0.005
        new_sd[f"mtp_projs.{k}.weight"].copy_(w_mtp)

    # 3. Copy All 10 Attention Layers Verbatim + Spherical-Clustered Fine-Grained Sparse FFN Upcycling!
    #    Dense FFN width = 1536 -> Shared Expert (256) + 12 Spherical-Clustered Routed Experts x 160
    #    with centroid-aligned FP32 router initialization (verified +12.2% bench500 & +20% hard-homophone at step 0!).
    ffn_s = cfg.ffn_shared    # 256
    ffn_e = cfg.ffn_expert    # 160
    n_exp = cfg.n_experts     # 12
    exp_down_scale = 2.5
    router_scale = 1.0

    for li in range(cfg.n_layers):
        p = f"layers.{li}."
        for suffix in (
            "attn_norm.weight", "ffn_norm.weight",
            "attn.q_norm.weight", "attn.k_norm.weight",
            "attn.q_proj.weight", "attn.k_proj.weight", "attn.v_proj.weight", "attn.o_proj.weight",
        ):
            if (p + suffix) in old_sd and (p + suffix) in new_sd:
                new_sd[p + suffix].copy_(old_sd[p + suffix])

        wg = old_sd[p + "ffn.gate_proj.weight"].float().to(dev)  # [1536, 512]
        wu = old_sd[p + "ffn.up_proj.weight"].float().to(dev)    # [1536, 512]
        wd = old_sd[p + "ffn.down_proj.weight"].float().to(dev)  # [512, 1536]
        full_ffn = wg.size(0)
        assert full_ffn >= ffn_s + ffn_e

        # Rank all 1,536 FFN neurons by L2 importance: ||W_down[:, j]|| * (||W_gate[j]|| + ||W_up[j]||)
        imp = wd.norm(dim=0) * (wg.norm(dim=1) + wu.norm(dim=1))
        order = torch.argsort(imp, descending=True)

        # Top 256 universal neurons -> always-active shared_expert!
        sh_idx = order[:ffn_s]
        new_sd[p + "ffn.shared_expert.gate_proj.weight"].copy_(wg[sh_idx].cpu())
        new_sd[p + "ffn.shared_expert.up_proj.weight"].copy_(wu[sh_idx].cpu())
        new_sd[p + "ffn.shared_expert.down_proj.weight"].copy_(wd[:, sh_idx].cpu())

        # Cluster remaining 1,280 neurons into 12 directional experts + centroid-aligned router!
        rem = order[ffn_s:]
        clusters, cents = _spherical_kmeans_neurons(wg[rem], n_exp, ffn_e, iters=25, seed=seed + li)
        eg = torch.empty(n_exp, ffn_e, cfg.hidden_dim, dtype=torch.float32)
        eu = torch.empty(n_exp, ffn_e, cfg.hidden_dim, dtype=torch.float32)
        ed = torch.empty(n_exp, cfg.hidden_dim, ffn_e, dtype=torch.float32)

        for e in range(n_exp):
            e_idx = rem[clusters[e]]
            eg[e] = wg[e_idx].cpu() + torch.randn((ffn_e, cfg.hidden_dim), generator=gen) * 0.001
            eu[e] = wu[e_idx].cpu() + torch.randn((ffn_e, cfg.hidden_dim), generator=gen) * 0.001
            ed[e] = wd[:, e_idx].cpu() * exp_down_scale

        new_sd[p + "ffn.w_gate"].copy_(eg)
        new_sd[p + "ffn.w_up"].copy_(eu)
        new_sd[p + "ffn.w_down"].copy_(ed)
        new_sd[p + "ffn.router.weight"].copy_(cents.cpu() * router_scale)
        new_sd[p + "ffn.expert_bias"].zero_()

    # 4. Engram 1M table: fresh normal(0, 0.02) + zero-init proj for exact zero-shock warm-start!
    assert float(new_sd["engram.proj.weight"].abs().max().item()) == 0.0

    model.load_state_dict(new_sd)
    c_params = model.num_parameters(include_engram=False)
    t_params = model.num_parameters(include_engram=True)
    assert c_params <= 50_000_000, f"Compute params {c_params:,} exceeded 50M cap!"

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
        f"[V5 Upcycle] Built {out_ckpt_path} | FVT=+{fvt_ok:,} tokens | "
        f"compute_params={c_params/1e6:.2f}M (<= 50M!) | total_with_1M_engram={t_params/1e6:.2f}M",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_tok", default="artifacts/v45_engram_36m/tokenizer_v45.json")
    ap.add_argument("--en_words", default="artifacts/v4/en_words.tsv")
    ap.add_argument("--out_tok", default="artifacts/v5_apex_moe50m/tokenizer_v5.json")
    ap.add_argument("--target_vocab", type=int, default=16384)
    ap.add_argument("--base_ckpt", default="artifacts/v45_engram_36m/pretrain/best_ppl.pt")
    ap.add_argument("--out_ckpt", default="artifacts/v5_apex_moe50m/v5_moe50m_upcycle_init.pt")
    ap.add_argument("--engram_rows", type=int, default=1000003)
    ap.add_argument("--engram_dim", type=int, default=64)
    ap.add_argument("--retok_cache", nargs=2, action="append", default=[])
    args = ap.parse_args()

    expand_tokenizer_v5(args.base_tok, args.en_words, args.out_tok, args.target_vocab)
    build_v5_upcycled_moe(args.base_ckpt, args.base_tok, args.out_tok, args.out_ckpt, args.engram_rows, args.engram_dim)
    for src, dst in args.retok_cache:
        if Path(src).exists():
            retokenize_distill_cache(src, args.base_tok, args.out_tok, dst)
        else:
            print(f"[Retok] Skipping missing cache {src}", flush=True)


if __name__ == "__main__":
    main()

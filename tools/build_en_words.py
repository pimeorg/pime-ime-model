"""Build clean compact English word lexicon (`en_words.tsv`) for V4 mixed CN-EN streaming decode.

Format: `<DisplayWord>\t<freq>` (no header, UTF-8 LF).
  - Curated core tech/daily mixed-CN-EN words get freq=100000 (`prior >= 0` in C11: protected from
    false Pinyin typo corruption like `api->拍`, `web->为`, `log->楼`, and eligible for EN typo correction).
  - Additional ~15k-20k clean English words from rime-wanxiang (`english.dict`, CC BY 4.0) exclude
    lowercase words that collide with valid Chinese Pinyin syllables (e.g. `you/she/can/man/long/shang`),
    eliminating false English takeover on pure Chinese Pinyin while unlocking full mixed CN-EN!
"""

import argparse
import json
from pathlib import Path


CURATED_EN = [
    # High-priority tech, AI, brand & daily CN-EN mixed words (freq=100000 -> prior >= 0)
    "Python", "PyTorch", "Docker", "Kubernetes", "Linux", "Windows", "macOS", "Android", "iOS",
    "Git", "GitHub", "GitLab", "PR", "API", "SQL", "MySQL", "PostgreSQL", "Redis", "Nginx",
    "JSON", "YAML", "XML", "CSV", "HTTP", "HTTPS", "SSH", "rssh", "CUDA", "BF16", "FP16", "INT4",
    "INT8", "ONNX", "WASM", "React", "Vue", "Node", "TypeScript", "JavaScript", "Rust", "Golang",
    "Go", "Java", "Swift", "Kotlin", "CMake", "Ninja", "Clang", "GCC", "MSVC", "VSCode", "Cursor",
    "OOM", "CPU", "GPU", "VRAM", "RAM", "ROM", "SSD", "AVX2", "NEON", "SIMD", "MoE", "FIM", "LLM",
    "Qwen", "DeepSeek", "Claude", "Gemini", "GPT", "ChatGPT", "OpenAI", "Google", "Apple",
    "Microsoft", "Amazon", "Meta", "NVIDIA", "Intel", "AMD", "PIME", "TSF", "IME", "PPT", "PDF",
    "Excel", "Word", "Outlook", "Chrome", "Edge", "Firefox", "Safari", "Slack", "Notion", "Figma",
    "Zoom", "Teams", "WeChat", "QQ", "Bilibili", "YouTube", "Twitter", "GitHub", "KPI", "OKR",
    "HR", "CEO", "CTO", "PM", "QA", "RD", "FE", "BE", "UI", "UX", "AI", "ML", "DL", "RL", "NLP",
    "OCR", "ASR", "TTS", "OS", "PC", "App", "Web", "Mac", "iPhone", "iPad", "WiFi", "Bluetooth",
    "USB", "HDMI", "LED", "LCD", "OLED", "HDR", "RGB", "PNG", "JPG", "SVG", "MP3", "MP4", "ZIP",
    "HTML", "CSS", "CLI", "SDK", "JDK", "NDK", "WSL", "VPN", "DNS", "CDN", "TCP", "UDP", "IP",
    "URL", "URI", "ID", "UUID", "JWT", "OAuth", "CRUD", "REST", "gRPC", "GraphQL", "CI", "CD",
    "DevOps", "K8s", "Ubuntu", "Debian", "CentOS", "Arch", "Shell", "PowerShell", "Terminal",
    "English", "Chinese", "hello", "world", "thanks", "sorry", "please", "ok", "OK", "yes",
    "good", "nice", "cool", "done", "wait", "bug", "debug", "review", "commit", "merge", "main",
    "master", "branch", "push", "pull", "fork", "diff", "repo", "issue", "rebase", "stash",
    "cherry", "log", "logs", "benchmark", "deadline", "offer", "email", "mail", "deploy", "test",
    "hotfix", "sync", "check", "code", "file", "files", "data", "demo", "docs", "doc", "user",
    "users", "admin", "root", "build", "fix", "todo", "note", "link", "ping", "curl", "bash",
    "vim", "pip", "npm", "yarn", "pnpm", "brew", "sudo", "chmod", "grep", "awk", "sed", "ssh",
    "update", "upgrade", "install", "uninstall", "config", "setting", "settings", "model", "train",
    "eval", "loss", "batch", "token", "tokens", "cache", "error", "warning", "crash", "panic",
    "timeout", "retry", "async", "await", "thread", "process", "memory", "kernel", "plugin",
    "script", "folder", "format", "search", "filter", "export", "import", "create", "delete",
    "remove", "insert", "append", "change", "select", "submit", "cancel", "return", "result",
    "status", "report", "detail", "target", "source", "output", "input", "server", "client",
    "host", "port", "proxy", "socket", "stream", "buffer", "queue", "stack", "heap", "tree",
    "graph", "hash", "table", "index", "query", "schema", "record", "field", "value", "key",
    "keys", "list", "dict", "map", "set", "get", "put", "post", "patch", "head", "open", "close",
    "read", "write", "save", "load", "copy", "paste", "undo", "redo", "next", "prev", "back",
    "home", "page", "size", "width", "height", "color", "font", "icon", "image", "video", "audio",
    "text", "string", "number", "float", "bool", "null", "none", "true", "false", "class",
    "struct", "enum", "func", "function", "method", "module", "package", "library", "framework",
    "project", "feature", "version", "release", "alpha", "beta", "prod", "staging", "local",
    "remote", "cloud", "edge", "node", "cluster", "pod", "service", "ingress", "volume", "secret",
    "meeting", "message", "chat", "group", "channel", "team", "work", "task", "plan", "goal",
    "idea", "design", "spec", "draft", "final", "start", "stop", "pause", "resume", "reset",
    "clear", "clean", "flush", "refresh", "reload", "restart", "reboot", "login", "logout",
    "signin", "signup", "token", "auth", "role", "scope", "limit", "quota", "rate", "speed",
    "latency", "metric", "trace", "alert", "monitor", "dashboard", "panel", "window", "dialog",
    "button", "menu", "tab", "bar", "view", "layout", "theme", "dark", "light", "style", "css",
    "python", "docker", "linux", "github", "vscode", "chrome", "windows", "iphone", "android",
    "macos", "wechat", "english", "terminal", "chatgpt", "deepseek", "claude", "gemini",
    "latte", "Latte", "espresso", "cappuccino", "mocha", "americano", "coffee", "pizza",
    "Steam", "steam", "Switch", "Discord", "discord", "Telegram", "telegram", "Spotify", "Netflix",
    "Ollama", "ollama", "Llama", "llama", "qwen", "notion", "figma", "slack", "zoom", "teams",
    "vllm", "triton", "lora", "gguf", "safetensors", "onnx", "pytorch", "cuda", "prompt", "agent",
    "mcp", "MCP", "markdown", "regex", "fastapi", "pandas", "numpy", "vite", "tailwind", "cargo",
    "cmake", "pytest", "emoji", "wifi", "bluetooth", "bilibili", "youtube", "twitter", "reddit",
    # Everyday Pinyin-colliding English words & modern 2025-2026 terms (unchained for 50M MoE context!)
    "run", "Run", "ping", "Ping", "can", "man", "long", "sun", "fun", "main", "mail", "fail",
    "line", "fine", "nine", "mine", "ban", "fan", "pan", "bin", "pin", "song", "hang", "bang",
    "send", "file", "check", "help", "fix", "issue", "status", "email", "meeting", "overtime",
    "Codex", "Antigravity", "Muon", "Engram", "TensorRT", "FlashAttention", "Feishu", "Doubao",
    "Kimi", "MacBook", "AirPods", "GraphQL", "WebSocket", "PostgreSQL", "SQLite", "MongoDB",
    "ClickHouse", "Cloudflare", "Vercel", "Supabase", "Tailwind", "NextJS", "Electron", "Tauri",
    "Flutter", "SwiftUI", "Neovim", "JetBrains", "PyCharm", "Xcode", "DirectML", "Vulkan",
    "WireGuard", "Tailscale", "Clash", "Mihomo", "OpenVPN", "HF", "FP8", "RoPE", "GQA", "SwiGLU",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--en_dict", default=r"E:\pime\pime-public-plugin\plugins\translate\pime-english-translate\assets\english.dict")
    ap.add_argument("--char_py", default=r"E:\pime\ime-model\artifacts\v4_char_pinyin.json")
    ap.add_argument("--out", default=r"E:\pime\ime-model\artifacts\v4\en_words.tsv")
    ap.add_argument("--min_freq", type=int, default=150)
    ap.add_argument("--max_words", type=int, default=22000)
    args = ap.parse_args()

    valid_syls = set()
    cp_path = Path(args.char_py)
    if cp_path.exists():
        cp = json.loads(cp_path.read_text(encoding="utf-8"))
        for syls in cp.values():
            for s in syls:
                valid_syls.add(s)

    entries = []
    seen = set()

    # 1. Curated high-priority mixed CN-EN words first
    for w in CURATED_EN:
        if not (2 <= len(w) <= 24) or not w.isascii() or not w.isalpha():
            continue
        k = w.lower()
        # Keep both capitalized and lowercase variants if explicitly listed (e.g. Python + python)
        if w in seen:
            continue
        seen.add(w)
        entries.append((w, 100000))

    seen_low = {w.lower() for w, _ in entries}

    # 2. Clean common English words from rime-wanxiang english.dict
    with open(args.en_dict, encoding="utf-8") as f:
        for line in f:
            if not line or line.startswith("#"):
                continue
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) < 3:
                continue
            disp = parts[1]
            try:
                freq = int(parts[2])
            except ValueError:
                continue
            if not (3 <= len(disp) <= 20) or not disp.isascii() or not disp.isalpha():
                continue
            low = disp.lower()
            if low in seen_low:
                continue
            # Never add lowercase words that collide with valid Mandarin syllables (e.g. you/she/can/man/long/shang)
            has_upper = any("A" <= c <= "Z" for c in disp)
            if low in valid_syls and not has_upper:
                continue
            # Skip short 3-letter all-caps obscure acronyms unless freq >= 500
            if len(disp) == 3 and disp.isupper() and freq < 500:
                continue
            if freq < args.min_freq and not (has_upper and freq >= 80):
                continue
            seen_low.add(low)
            entries.append((disp, freq))
            if len(entries) >= args.max_words:
                break

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="\n") as f:
        for w, fr in entries:
            f.write(f"{w}\t{fr}\n")
    size_kb = out_path.stat().st_size / 1024.0
    print(f"Wrote {len(entries):,} clean English words ({size_kb:.1f} KB) -> {out_path}")


if __name__ == "__main__":
    main()

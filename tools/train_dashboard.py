"""
Local Zero-Dependency Web Dashboard for Remote RTX 4060 (`rssh`) IME V4 Training.

Usage:
    python tools/train_dashboard.py --port 8765 --interval 20
Open in browser:
    http://127.0.0.1:8765
"""

import argparse
from datetime import datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import re
import subprocess
import threading
import time
from pathlib import Path

REMOTE_ONE_SHOT = (
    "RUN_DIR=~/ime-model/artifacts/v45_engram_36m; "
    "MET_FILE=\"$RUN_DIR/pretrain/metrics.jsonl\"; "
    "EVAL_FILE=\"$RUN_DIR/eval_v45_engram_36m_q4.json\"; "
    "if [ ! -f \"$RUN_DIR/pipeline.log\" ]; then "
    "  RUN_DIR=~/ime-model/artifacts/v4_mid36m; "
    "  MET_FILE=\"$RUN_DIR/mid_36m_pretrain/metrics.jsonl\"; "
    "  EVAL_FILE=\"$RUN_DIR/eval_mid_36m_v4_q4.json\"; "
    "fi; "
    "echo '===GPU==='; "
    "nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw --format=csv,noheader 2>/dev/null || true; "
    "echo '===DISK==='; "
    "df -h ~ | tail -n 1; "
    "echo '===PROC==='; "
    "ps aux | grep -E 'run_4060_|build_corpus_v4|build_v45_fvt|prepare_tokens_v4|pretrain_v4|build_distill_cache_v4|distill_v4|export_and_eval_v4' | grep -v grep || true; "
    "echo '===METRICS==='; "
    "cat \"$MET_FILE\" 2>/dev/null || true; "
    "echo '===STEPS==='; "
    "grep -E '^step |\\[STAGE |\\[DistillCache\\]|\\[StudentFilter|\\[DistillV4|\\[EVAL step|\\[EMA  step|\\[WARM-START|\\[PQ16 Calib|PIPELINE COMPLETE' \"$RUN_DIR/pipeline.log\" 2>/dev/null | tail -n 700 || true; "
    "echo '===TAIL==='; "
    "tail -n 45 \"$RUN_DIR/pipeline.log\" 2>/dev/null || true; "
    "echo '===EVAL_FINAL==='; "
    "cat \"$EVAL_FILE\" 2>/dev/null || true; "
    "echo '===END_FRAME==='"
)
CACHE_PATH = Path("artifacts/v4_dashboard_cache.json")

RE_STEP = re.compile(
    r"^step\s+(\d+)/(\d+)\s+\(\s*([0-9.]+)M tok\)\s*\|\s*"
    r"lm=([0-9.]+)\s+mtp=([0-9.]+)(?:\s+pince=[0-9.]+)?\s+lr=([0-9.eE+-]+)\s+gn=([0-9.]+)\s+"
    r"tok/s=([0-9,]+)\s+ETA=([0-9.]+)m"
)
RE_DISTILL_CACHE = re.compile(
    r"\[DistillCache\]\s+([0-9,]+)/([0-9,]+)\s*\|\s*teacher_top1_agree=([0-9.]+)%\s*\|\s*([0-9.]+)\s+ex/s\s*\|\s*ETA=([0-9.]+)m"
)
RE_DISTILL_STEP = re.compile(
    r"(?:\[DistillV4\]\s+)?step\s+(\d+)/(\d+)\s*\|\s*lm=([0-9.]+)\s+kd=([0-9.]+)\s+(?:gt_acc|gt)=([0-9.]+)%\s+(?:t_agree|ta)=([0-9.]+)%\s+lr=([0-9.eE+-]+)"
)
RE_STAGE = re.compile(r"\[(20\d\d-\d\d-\d\d \d\d:\d\d:\d\d)\]\s+\[(STAGE [^\]]+)\]\s*(.*)")

STATE_LOCK = threading.Lock()
STATE = {
    "ok": False,
    "error": "正在首次拉取远程 4060 状态...",
    "updated_at": None,
    "poll_ms": 0,
    "gpu": {},
    "disk": "",
    "procs": [],
    "stage": "初始化",
    "stage_detail": "",
    "stages_seen": [],
    "steps": [],
    "metrics": [],
    "distill_cache": None,
    "distill_steps": [],
    "eval_final": None,
    "tail": [],
    "eta_finish": None,
}
FORCE_POLL = threading.Event()


def parse_sections(raw: str) -> dict[str, list[str]]:
    secs: dict[str, list[str]] = {}
    cur = None
    for line in raw.splitlines():
        m = re.match(r"^===([A-Z_]+)===$", line.strip())
        if m:
            cur = m.group(1)
            secs[cur] = []
        elif cur is not None:
            secs[cur].append(line)
    return secs


def apply_frame(raw: str, poll_ms: int = 0) -> None:
    try:
        secs = parse_sections(raw)
        if "GPU" not in secs:
            return

        # GPU
        gpu = {}
        gpu_lines = [ln.strip() for ln in secs.get("GPU", []) if ln.strip()]
        if gpu_lines:
            parts = [p.strip() for p in gpu_lines[0].split(",")]
            if len(parts) >= 6:
                gpu = {
                    "name": parts[0],
                    "util": float(re.sub(r"[^0-9.]", "", parts[1]) or 0),
                    "mem_used": float(re.sub(r"[^0-9.]", "", parts[2]) or 0),
                    "mem_total": float(re.sub(r"[^0-9.]", "", parts[3]) or 8188),
                    "temp": float(re.sub(r"[^0-9.]", "", parts[4]) or 0),
                    "power": float(re.sub(r"[^0-9.]", "", parts[5]) or 0),
                }

        # Disk & procs
        disk = " ".join(secs.get("DISK", [])).strip()
        procs = [ln.strip() for ln in secs.get("PROC", []) if ln.strip()]

        # Metrics JSONL
        metrics = []
        for ln in secs.get("METRICS", []):
            ln = ln.strip()
            if not ln:
                continue
            try:
                metrics.append(json.loads(ln))
            except Exception:
                pass

        # Steps & stages
        steps = []
        stages_seen = []
        distill_cache = None
        distill_steps = []
        pipeline_done = False

        for ln in secs.get("STEPS", []):
            s = ln.strip()
            if "PIPELINE COMPLETE" in s:
                pipeline_done = True
            ms = RE_STAGE.search(s)
            if ms:
                stages_seen.append({"time": ms.group(1), "name": ms.group(2), "desc": ms.group(3)})
                continue
            m = RE_STEP.match(s)
            if m:
                steps.append({
                    "step": int(m.group(1)),
                    "total_steps": int(m.group(2)),
                    "tokens_m": float(m.group(3)),
                    "lm": float(m.group(4)),
                    "mtp": float(m.group(5)),
                    "lr": float(m.group(6)),
                    "gn": float(m.group(7)),
                    "tps": int(m.group(8).replace(",", "")),
                    "eta_m": float(m.group(9)),
                })
                continue
            mc = RE_DISTILL_CACHE.search(s)
            if mc:
                distill_cache = {
                    "done": int(mc.group(1).replace(",", "")),
                    "total": int(mc.group(2).replace(",", "")),
                    "agree": float(mc.group(3)),
                    "rate": float(mc.group(4)),
                    "eta_m": float(mc.group(5)),
                }
                continue
            md = RE_DISTILL_STEP.match(s)
            if md:
                distill_steps.append({
                    "step": int(md.group(1)),
                    "total": int(md.group(2)),
                    "lm": float(md.group(3)),
                    "kd": float(md.group(4)),
                    "gt": float(md.group(5)),
                    "ta": float(md.group(6)),
                    "lr": float(md.group(7)),
                })

        # Final eval json
        eval_final = None
        ef_txt = "\n".join(secs.get("EVAL_FINAL", [])).strip()
        if ef_txt:
            try:
                eval_final = json.loads(ef_txt)
            except Exception:
                pass

        # Active stage & ETA wall clock
        stage = "已完成" if pipeline_done else (stages_seen[-1]["name"] if stages_seen else "运行中")
        stage_detail = "全流程收官" if pipeline_done else (stages_seen[-1]["desc"] if stages_seen else "")
        if not pipeline_done and not procs:
            stage = "已停止 / 空闲"

        eta_finish = None
        if not pipeline_done:
            if stage.startswith("STAGE 2") and steps:
                eta_m = steps[-1]["eta_m"]
                eta_finish = (datetime.now() + timedelta(minutes=eta_m)).strftime("%m-%d %H:%M")
            elif distill_cache and stage.startswith("STAGE 3a"):
                eta_finish = (datetime.now() + timedelta(minutes=distill_cache["eta_m"])).strftime("%m-%d %H:%M")

        tail = [ln for ln in secs.get("TAIL", [])]

        with STATE_LOCK:
            STATE.update({
                "ok": True,
                "error": None,
                "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "poll_ms": poll_ms,
                "gpu": gpu,
                "disk": disk,
                "procs": procs,
                "stage": stage,
                "stage_detail": stage_detail,
                "stages_seen": stages_seen,
                "steps": steps,
                "metrics": metrics,
                "distill_cache": distill_cache,
                "distill_steps": distill_steps,
                "eval_final": eval_final,
                "tail": tail,
                "eta_finish": eta_finish,
            })
            snap = dict(STATE)
        try:
            CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
            CACHE_PATH.write_text(json.dumps(snap, ensure_ascii=False), encoding="utf-8")
        except Exception:
            pass
    except Exception as e:
        with STATE_LOCK:
            STATE["error"] = f"解析异常（保留上次数据）: {e}"


ACTIVE_PROC_LOCK = threading.Lock()
ACTIVE_PROC = None


def stream_loop(interval: int) -> None:
    """Maintain ONE persistent rssh streaming connection (avoids repeated 10-15s SSH handshakes & drops!)."""
    global ACTIVE_PROC
    if CACHE_PATH.exists():
        try:
            cached = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
            with STATE_LOCK:
                STATE.update(cached)
                STATE["error"] = None
        except Exception:
            pass

    loop_cmd = f"while true; do {REMOTE_ONE_SHOT}; sleep {max(5, int(interval))}; done"
    consec_drops = 0

    while True:
        t_conn = time.perf_counter()
        proc = None
        try:
            proc = subprocess.Popen(
                ["rssh", loop_cmd],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )
            with ACTIVE_PROC_LOCK:
                ACTIVE_PROC = proc

            buf: list[str] = []
            got_frame = False
            assert proc.stdout is not None
            for line in proc.stdout:
                if line.strip() == "===END_FRAME===":
                    consec_drops = 0
                    got_frame = True
                    ms = int((time.perf_counter() - t_conn) * 1000) if not STATE["updated_at"] else 50
                    apply_frame("".join(buf), poll_ms=ms)
                    buf.clear()
                else:
                    buf.append(line)

            err_txt = ""
            try:
                if proc.stderr is not None:
                    err_txt = proc.stderr.read().strip().splitlines()[-1]
            except Exception:
                pass
            proc.wait(timeout=3)
            consec_drops = 1 if got_frame else (consec_drops + 1)
            if consec_drops >= 3:
                with STATE_LOCK:
                    STATE["error"] = f"rssh 长连接重连中（已保留上次数据）: {err_txt or 'connection closed'}"
        except Exception as e:
            consec_drops += 1
            if consec_drops >= 3:
                with STATE_LOCK:
                    STATE["error"] = f"rssh 长连接异常（自动重连中）: {e}"
        finally:
            if proc is not None and proc.poll() is None:
                try:
                    proc.kill()
                except Exception:
                    pass
            with ACTIVE_PROC_LOCK:
                if ACTIVE_PROC is proc:
                    ACTIVE_PROC = None
        time.sleep(2.5)


def trigger_immediate_refresh() -> None:
    def _one():
        t0 = time.perf_counter()
        try:
            p = subprocess.run(
                ["rssh", REMOTE_ONE_SHOT],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=30,
            )
            if p.returncode == 0 and "===GPU===" in p.stdout:
                apply_frame(p.stdout, poll_ms=int((time.perf_counter() - t0) * 1000))
        except Exception:
            pass
    threading.Thread(target=_one, daemon=True).start()


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>IME V4 · RTX 4060 实时炼丹看板</title>
<style>
  :root {
    --bg: #0b1020; --card: #121a2f; --card2: #16213b; --border: #233052;
    --text: #e6edf7; --muted: #8fa3c4; --blue: #4f9cff; --cyan: #22d3ee;
    --green: #34d399; --amber: #fbbf24; --rose: #fb7185; --violet: #a78bfa;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Microsoft YaHei", sans-serif;
    background: var(--bg); color: var(--text); line-height: 1.45;
  }
  .wrap { max-width: 1420px; margin: 0 auto; padding: 18px 20px 40px; }
  header {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 12px; margin-bottom: 16px; padding-bottom: 14px; border-bottom: 1px solid var(--border);
  }
  .title { font-size: 20px; font-weight: 700; display: flex; align-items: center; gap: 10px; }
  .badge {
    font-size: 12px; padding: 3px 10px; border-radius: 999px; font-weight: 600;
    background: rgba(52,211,153,.15); color: var(--green); border: 1px solid rgba(52,211,153,.35);
  }
  .badge.warn { background: rgba(251,191,36,.15); color: var(--amber); border-color: rgba(251,191,36,.35); }
  .badge.err { background: rgba(251,113,133,.15); color: var(--rose); border-color: rgba(251,113,133,.35); }
  .controls { display: flex; align-items: center; gap: 10px; font-size: 13px; color: var(--muted); }
  button {
    background: var(--card2); color: var(--text); border: 1px solid var(--border);
    padding: 6px 13px; border-radius: 8px; cursor: pointer; font-size: 13px; font-weight: 600;
  }
  button:hover { border-color: var(--blue); color: var(--blue); }
  .errbar {
    background: rgba(251,191,36,.12); border: 1px solid rgba(251,191,36,.35);
    color: var(--amber); padding: 8px 12px; border-radius: 8px; margin-bottom: 14px; font-size: 13px;
    display: none;
  }
  .grid4 { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; margin-bottom: 14px; }
  .grid2 { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 14px; margin-bottom: 14px; }
  @media (max-width: 980px) { .grid4 { grid-template-columns: repeat(2, 1fr); } .grid2 { grid-template-columns: 1fr; } }
  .card {
    background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 14px 16px;
  }
  .k-label { font-size: 12px; color: var(--muted); margin-bottom: 6px; display: flex; justify-content: space-between; }
  .k-val { font-size: 24px; font-weight: 700; letter-spacing: -.3px; }
  .k-sub { font-size: 12px; color: var(--muted); margin-top: 4px; }
  .pbar {
    width: 100%; height: 10px; background: #0c1326; border-radius: 999px; overflow: hidden;
    border: 1px solid var(--border); margin: 10px 0 6px;
  }
  .pbar > div { height: 100%; background: linear-gradient(90deg, var(--blue), var(--cyan), var(--green)); transition: width .5s; }
  .card-h {
    display: flex; align-items: center; justify-content: space-between; margin-bottom: 10px;
    font-size: 14px; font-weight: 700;
  }
  .legend { display: flex; gap: 12px; font-size: 12px; color: var(--muted); flex-wrap: wrap; }
  .dot { display: inline-block; width: 9px; height: 9px; border-radius: 50%; margin-right: 4px; }
  svg.chart { width: 100%; height: 250px; display: block; background: #0d1428; border-radius: 8px; }
  .cat-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px 18px; }
  @media (max-width: 720px) { .cat-grid { grid-template-columns: 1fr; } }
  .cat-row { font-size: 13px; }
  .cat-top { display: flex; justify-content: space-between; margin-bottom: 3px; }
  .cat-bar { height: 8px; background: #0c1326; border-radius: 999px; overflow: hidden; }
  .cat-fill { height: 100%; border-radius: 999px; background: linear-gradient(90deg, var(--blue), var(--green)); }
  pre.log {
    margin: 0; background: #080d1a; border: 1px solid var(--border); border-radius: 8px;
    padding: 12px; font-size: 12px; line-height: 1.5; color: #b7c7e2; overflow-x: auto;
    max-height: 300px; overflow-y: auto; font-family: "Cascadia Code", Consolas, monospace;
  }
  table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
  th, td { padding: 6px 8px; border-bottom: 1px solid var(--border); text-align: right; }
  th:first-child, td:first-child { text-align: left; }
  th { color: var(--muted); font-weight: 600; }
  .pill { display: inline-block; padding: 1px 7px; border-radius: 6px; font-size: 11.5px; background: var(--card2); border: 1px solid var(--border); }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div class="title">
      <span>IME V4 · Mid-36M 实时炼丹看板</span>
      <span id="stageBadge" class="badge">连接中...</span>
    </div>
    <div class="controls">
      <span id="updatedAt">上次更新: --</span>
      <span id="pollInfo"></span>
      <button onclick="forceRefresh()">立即刷新</button>
    </div>
  </header>

  <div id="errBar" class="errbar"></div>

  <!-- Top KPI Row -->
  <div class="grid4">
    <div class="card">
      <div class="k-label"><span>训练进度 (Stage 2 · 3.0B)</span><span id="pctText">--%</span></div>
      <div class="k-val" id="stepVal">--</div>
      <div class="pbar"><div id="progFill" style="width:0%"></div></div>
      <div class="k-sub" id="etaVal">ETA: --</div>
    </div>
    <div class="card">
      <div class="k-label"><span>500 题零泄漏评测 (lp=0)</span><span id="evalStepTag">--</span></div>
      <div class="k-val" id="b500Val" style="color:var(--green)">--</div>
      <div class="k-sub" id="b500Sub">Top-3: -- ｜ val_ppl: --</div>
    </div>
    <div class="card">
      <div class="k-label"><span>当前 Loss / 速度</span><span id="lrTag">lr --</span></div>
      <div class="k-val" id="lossVal" style="color:var(--cyan)">--</div>
      <div class="k-sub" id="speedSub">tok/s: -- ｜ gn: -- ｜ mtp: --</div>
    </div>
    <div class="card">
      <div class="k-label"><span>RTX 4060 硬件遥测</span><span id="gpuTemp">--°C</span></div>
      <div class="k-val" id="gpuUtil" style="color:var(--amber)">--%</div>
      <div class="k-sub" id="gpuSub">显存: -- ｜ 功耗: -- ｜ 磁盘: --</div>
    </div>
  </div>

  <!-- Charts Row 1 -->
  <div class="grid2">
    <div class="card">
      <div class="card-h">
        <span>训练 Loss 曲线（LM & MTP）</span>
        <div class="legend">
          <span><i class="dot" style="background:var(--cyan)"></i>LM Loss</span>
          <span><i class="dot" style="background:var(--violet)"></i>MTP Loss</span>
        </div>
      </div>
      <svg id="chartLoss" class="chart" viewBox="0 0 640 250"></svg>
    </div>
    <div class="card">
      <div class="card-h">
        <span>500 题 Top-1 / Top-3 &amp; Val PPL 曲线</span>
        <div class="legend">
          <span><i class="dot" style="background:var(--green)"></i>Top-1 %</span>
          <span><i class="dot" style="background:var(--blue)"></i>Top-3 %</span>
          <span><i class="dot" style="background:var(--amber)"></i>Val PPL (右轴)</span>
        </div>
      </div>
      <svg id="chartBench" class="chart" viewBox="0 0 640 250"></svg>
    </div>
  </div>

  <!-- Charts Row 2 -->
  <div class="grid2">
    <div class="card">
      <div class="card-h">
        <span>8 大类最新 500 题细分得分</span>
        <span id="catSub" style="font-size:12px;color:var(--muted)">参考：WeType 72.0% ｜ Mini-14M 88.6% ｜ Qwen3-4B 96.6%</span>
      </div>
      <div id="catGrid" class="cat-grid"></div>
    </div>
    <div class="card">
      <div class="card-h">
        <span>学习率 LR &amp; 梯度范数 GN 曲线</span>
        <div class="legend">
          <span><i class="dot" style="background:var(--amber)"></i>LR (×1e-4)</span>
          <span><i class="dot" style="background:var(--rose)"></i>Grad Norm</span>
        </div>
      </div>
      <svg id="chartLrGn" class="chart" viewBox="0 0 640 250"></svg>
    </div>
  </div>

  <!-- Eval History Table -->
  <div class="card" style="margin-bottom:14px;">
    <div class="card-h">
      <span>历史评测节点记录（每 1,000 步自动落盘）</span>
      <span id="stageTimeline" style="font-size:12px;color:var(--muted)"></span>
    </div>
    <div style="overflow-x:auto;">
      <table>
        <thead>
          <tr>
            <th>Step</th><th>Tokens</th><th>LR</th><th>Val PPL</th><th>Next Top-1</th>
            <th>500题 Top-1</th><th>Top-3</th><th>高频</th><th>长句</th><th>混拼</th><th>中英</th><th>硬同音</th><th>FIM</th><th>纠错</th>
          </tr>
        </thead>
        <tbody id="evalTbody"><tr><td colspan="14" style="text-align:center;color:var(--muted)">等待评测节点...</td></tr></tbody>
      </table>
    </div>
  </div>

  <!-- Live Log Tail -->
  <div class="card">
    <div class="card-h">
      <span>实时远程日志（~/ime-model/artifacts/v4_mid36m/pipeline.log）</span>
      <span id="procInfo" style="font-size:12px;color:var(--muted)"></span>
    </div>
    <pre id="logTail" class="log">加载中...</pre>
  </div>
</div>

<script>
const CAT_LABELS = {
  highfreq_nonreg: "高频防回退 (80)",
  long_sentence: "长句整句 (60)",
  mixed_pinyin: "混拼/撇号 (60)",
  mixed_cn_en_keystroke: "中英混输 (70)",
  hard_homophone: "硬同音辨析 (80)",
  cursor_fim: "光标 FIM (70)",
  typo_and_boundary: "纠错边界 (40)",
  calibration_probe: "校准探针 (40)"
};

function esc(s) {
  return String(s).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;");
}

function drawMultiLine(svgId, series, opts = {}) {
  const svg = document.getElementById(svgId);
  const W = 640, H = 250, PL = 52, PR = opts.rightAxis ? 48 : 18, PT = 16, PB = 28;
  const pw = W - PL - PR, ph = H - PT - PB;
  const allX = series.flatMap(s => s.pts.map(p => p[0]));
  if (allX.length === 0) {
    svg.innerHTML = `<text x="${W/2}" y="${H/2}" fill="#64748b" font-size="13" text-anchor="middle">等待数据点...</text>`;
    return;
  }
  let xMin = Math.min(...allX), xMax = Math.max(...allX);
  if (xMax === xMin) { xMin = Math.max(0, xMin - 1); xMax = xMax + 1; }

  const leftSeries = series.filter(s => !s.right);
  const rightSeries = series.filter(s => s.right);
  const getRange = (arr, fixedMin, fixedMax) => {
    const ys = arr.flatMap(s => s.pts.map(p => p[1]));
    if (!ys.length) return [0, 1];
    let lo = fixedMin !== undefined ? fixedMin : Math.min(...ys);
    let hi = fixedMax !== undefined ? fixedMax : Math.max(...ys);
    if (hi === lo) { lo -= 1; hi += 1; }
    const pad = (hi - lo) * 0.08;
    return [fixedMin !== undefined ? lo : lo - pad, fixedMax !== undefined ? hi : hi + pad];
  };
  const [yMin, yMax] = getRange(leftSeries, opts.yMin, opts.yMax);
  const [rMin, rMax] = getRange(rightSeries, opts.rMin, opts.rMax);

  const sx = x => PL + ((x - xMin) / (xMax - xMin)) * pw;
  const sy = (y, r) => {
    const [a, b] = r ? [rMin, rMax] : [yMin, yMax];
    return PT + ph - ((y - a) / (b - a)) * ph;
  };

  let out = "";
  // Grid lines
  for (let i = 0; i <= 4; i++) {
    const y = PT + (ph * i) / 4;
    const val = yMax - ((yMax - yMin) * i) / 4;
    out += `<line x1="${PL}" y1="${y}" x2="${W-PR}" y2="${y}" stroke="#1c2744" stroke-width="1"/>`;
    out += `<text x="${PL-6}" y="${y+4}" fill="#7c92b8" font-size="11" text-anchor="end">${val.toFixed(opts.yDec ?? 2)}</text>`;
    if (opts.rightAxis && rightSeries.length) {
      const rv = rMax - ((rMax - rMin) * i) / 4;
      out += `<text x="${W-PR+6}" y="${y+4}" fill="#fbbf24" font-size="11" text-anchor="start">${rv.toFixed(1)}</text>`;
    }
  }
  // X labels
  for (let i = 0; i <= 4; i++) {
    const x = PL + (pw * i) / 4;
    const xv = xMin + ((xMax - xMin) * i) / 4;
    const lbl = opts.xFmt ? opts.xFmt(xv) : Math.round(xv);
    out += `<text x="${x}" y="${H-8}" fill="#7c92b8" font-size="11" text-anchor="middle">${lbl}</text>`;
  }
  // Reference dashed lines
  if (opts.refs) {
    for (const ref of opts.refs) {
      if (ref.y >= yMin && ref.y <= yMax) {
        const yy = sy(ref.y, false);
        out += `<line x1="${PL}" y1="${yy}" x2="${W-PR}" y2="${yy}" stroke="${ref.color}" stroke-dasharray="4 4" stroke-opacity="0.55"/>`;
        out += `<text x="${W-PR-4}" y="${yy-3}" fill="${ref.color}" font-size="10" text-anchor="end" opacity="0.85">${ref.label}</text>`;
      }
    }
  }
  // Lines & dots
  for (const s of series) {
    if (!s.pts.length) continue;
    const d = s.pts.map((p, idx) => `${idx===0?"M":"L"}${sx(p[0]).toFixed(1)},${sy(p[1], s.right).toFixed(1)}`).join(" ");
    out += `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="${s.width || 2.2}" stroke-linejoin="round"/>`;
    if (s.pts.length <= 40) {
      for (const p of s.pts) {
        out += `<circle cx="${sx(p[0]).toFixed(1)}" cy="${sy(p[1], s.right).toFixed(1)}" r="3.3" fill="${s.color}"><title>${s.name}: ${p[1]} @ ${opts.xFmt?opts.xFmt(p[0]):p[0]}</title></circle>`;
      }
    } else {
      const lp = s.pts[s.pts.length - 1];
      out += `<circle cx="${sx(lp[0]).toFixed(1)}" cy="${sy(lp[1], s.right).toFixed(1)}" r="3.5" fill="${s.color}"/>`;
    }
  }
  svg.innerHTML = out;
}

function render(d) {
  const errBar = document.getElementById("errBar");
  if (d.error) { errBar.style.display = "block"; errBar.textContent = d.error; }
  else { errBar.style.display = "none"; }

  const badge = document.getElementById("stageBadge");
  badge.textContent = d.stage + (d.stage_detail ? " · " + d.stage_detail.slice(0, 38) : "");
  badge.className = "badge" + (d.stage.includes("停止") ? " err" : (!d.ok ? " warn" : ""));

  document.getElementById("updatedAt").textContent = "上次更新: " + (d.updated_at || "--");
  document.getElementById("pollInfo").textContent = d.poll_ms ? `(${d.poll_ms}ms)` : "";

  // GPU
  const g = d.gpu || {};
  document.getElementById("gpuUtil").textContent = g.util !== undefined ? `${g.util.toFixed(0)}%` : "--%";
  document.getElementById("gpuTemp").textContent = g.temp !== undefined ? `${g.temp.toFixed(1)}°C` : "--°C";
  const diskParts = (d.disk || "").split(/\s+/);
  const diskAvail = diskParts.length >= 4 ? `剩余 ${diskParts[3]} (${diskParts[4]||""})` : "--";
  document.getElementById("gpuSub").textContent =
    `显存 ${Math.round(g.mem_used||0)}/${Math.round(g.mem_total||8188)} MiB ｜ ${(g.power||0).toFixed(1)} W ｜ 盘 ${diskAvail}`;

  // Steps (Stage 2 Pretrain OR Stage 3a/3b Distill)
  const steps = d.steps || [];
  if (d.distill_steps && d.distill_steps.length && d.stage.includes("STAGE 3b")) {
    const ld = d.distill_steps[d.distill_steps.length - 1];
    const pct = 100 * ld.step / ld.total;
    document.getElementById("pctText").textContent = pct.toFixed(1) + "% (蒸馏)";
    document.getElementById("stepVal").textContent = `${ld.step} / ${ld.total}`;
    document.getElementById("progFill").style.width = Math.min(100, pct).toFixed(2) + "%";
    document.getElementById("etaVal").textContent = `Stage 3b 蒸馏中 ｜ gt=${ld.gt.toFixed(1)}% ta=${ld.ta.toFixed(1)}%`;
    document.getElementById("lossVal").textContent = `lm ${ld.lm.toFixed(3)} / kd ${ld.kd.toFixed(3)}`;
  } else if (d.distill_cache && d.stage.includes("STAGE 3a")) {
    const dc = d.distill_cache;
    const pct = 100 * dc.done / Math.max(1, dc.total);
    document.getElementById("pctText").textContent = pct.toFixed(1) + "% (教师打分)";
    document.getElementById("stepVal").textContent = `${dc.done.toLocaleString()} / ${dc.total.toLocaleString()}`;
    document.getElementById("progFill").style.width = Math.min(100, pct).toFixed(2) + "%";
    document.getElementById("etaVal").textContent = `Qwen3-4B ${dc.rate.toFixed(1)} ex/s ｜ 剩 ${dc.eta_m.toFixed(0)}m`;
    document.getElementById("lossVal").textContent = `Agree ${dc.agree.toFixed(1)}%`;
  } else if (steps.length) {
    const last = steps[steps.length - 1];
    const pct = (100 * last.step / last.total_steps);
    document.getElementById("pctText").textContent = pct.toFixed(1) + "%";
    document.getElementById("stepVal").textContent = `${last.step.toLocaleString()} / ${last.total_steps.toLocaleString()}`;
    document.getElementById("progFill").style.width = Math.min(100, pct).toFixed(2) + "%";
    document.getElementById("etaVal").textContent =
      `${last.tokens_m.toFixed(1)}M / 3000M tok ｜ 剩 ${(last.eta_m/60).toFixed(1)}h` + (d.eta_finish ? ` (预计 ${d.eta_finish})` : "");
    document.getElementById("lossVal").textContent = last.lm.toFixed(4);
    document.getElementById("lrTag").textContent = `lr ${last.lr.toExponential(2)}`;
    document.getElementById("speedSub").textContent =
      `${last.tps.toLocaleString()} tok/s ｜ gn ${last.gn.toFixed(2)} ｜ mtp ${last.mtp.toFixed(3)}`;
  }

  // Metrics
  const mets = d.metrics || [];
  if (mets.length) {
    const lm = mets[mets.length - 1];
    const best = mets.reduce((a, b) => (b.bench500_top1_pct >= a.bench500_top1_pct ? b : a), mets[0]);
    document.getElementById("evalStepTag").textContent = `step ${lm.step} (最佳 ${best.bench500_top1_pct.toFixed(2)}%)`;
    document.getElementById("b500Val").textContent = `${lm.bench500_top1_pct.toFixed(2)}%`;
    document.getElementById("b500Sub").textContent =
      `Top-3: ${lm.bench500_top3_pct.toFixed(2)}% ｜ val_ppl: ${lm.val_ppl.toFixed(2)} ｜ Next-1: ${(lm.top1*100).toFixed(2)}%`;

    // Category bars
    const cats = lm.by_cat || {};
    document.getElementById("catGrid").innerHTML = Object.entries(CAT_LABELS).map(([k, label]) => {
      const v = cats[k] ?? 0;
      return `<div class="cat-row"><div class="cat-top"><span>${label}</span><b>${v.toFixed(1)}%</b></div><div class="cat-bar"><div class="cat-fill" style="width:${Math.min(100,v)}%"></div></div></div>`;
    }).join("");

    // Table
    document.getElementById("evalTbody").innerHTML = mets.slice().reverse().map(m => {
      const c = m.by_cat || {};
      return `<tr>
        <td><b>${m.step}</b></td>
        <td>${(m.tokens/1e6).toFixed(1)}M</td>
        <td>${Number(m.lr).toExponential(1)}</td>
        <td>${m.val_ppl.toFixed(2)}</td>
        <td>${(m.top1*100).toFixed(1)}%</td>
        <td style="color:var(--green);font-weight:700">${m.bench500_top1_pct.toFixed(2)}%</td>
        <td>${m.bench500_top3_pct.toFixed(1)}%</td>
        <td>${(c.highfreq_nonreg??0).toFixed(1)}</td>
        <td>${(c.long_sentence??0).toFixed(1)}</td>
        <td>${(c.mixed_pinyin??0).toFixed(1)}</td>
        <td>${(c.mixed_cn_en_keystroke??0).toFixed(1)}</td>
        <td>${(c.hard_homophone??0).toFixed(1)}</td>
        <td>${(c.cursor_fim??0).toFixed(1)}</td>
        <td>${(c.typo_and_boundary??0).toFixed(1)}</td>
      </tr>`;
    }).join("");
  }

  // Charts
  drawMultiLine("chartLoss", [
    { name: "LM Loss", color: "#22d3ee", pts: steps.map(s => [s.tokens_m, s.lm]) },
    { name: "MTP Loss", color: "#a78bfa", pts: steps.map(s => [s.tokens_m, s.mtp]) }
  ], { xFmt: v => v.toFixed(0) + "M", yDec: 2 });

  drawMultiLine("chartBench", [
    { name: "500题 Top-1 %", color: "#34d399", pts: mets.map(m => [m.tokens/1e6, m.bench500_top1_pct]) },
    { name: "500题 Top-3 %", color: "#4f9cff", pts: mets.map(m => [m.tokens/1e6, m.bench500_top3_pct]) },
    { name: "Val PPL", color: "#fbbf24", right: true, pts: mets.map(m => [m.tokens/1e6, m.val_ppl]) }
  ], {
    rightAxis: true, yMin: 60, yMax: 100, yDec: 0, xFmt: v => v.toFixed(0) + "M",
    refs: [
      { y: 72.0, color: "#94a3b8", label: "WeType 72.0%" },
      { y: 88.6, color: "#38bdf8", label: "Mini-14M 88.6%" },
      { y: 92.2, color: "#a78bfa", label: "V3 Pro 92.2%" },
      { y: 96.6, color: "#34d399", label: "Qwen3-4B 96.6%" }
    ]
  });

  drawMultiLine("chartLrGn", [
    { name: "LR (×1e-4)", color: "#fbbf24", pts: steps.map(s => [s.tokens_m, s.lr * 1e4]) },
    { name: "Grad Norm", color: "#fb7185", pts: steps.map(s => [s.tokens_m, Math.min(s.gn, 10)]) }
  ], { xFmt: v => v.toFixed(0) + "M", yDec: 2 });

  // Stages & procs & log
  const stg = (d.stages_seen || []).map(x => `${x.name} (${x.time.slice(11,16)})`).join(" → ");
  document.getElementById("stageTimeline").textContent = stg;
  document.getElementById("procInfo").textContent = `活跃远程进程: ${(d.procs||[]).length}`;
  const logEl = document.getElementById("logTail");
  const atBottom = logEl.scrollHeight - logEl.scrollTop - logEl.clientHeight < 40;
  logEl.textContent = (d.tail || []).join("\n") || "暂无日志";
  if (atBottom) logEl.scrollTop = logEl.scrollHeight;
}

async function fetchStatus() {
  try {
    const r = await fetch("/api/status");
    const d = await r.json();
    render(d);
  } catch (e) {
    document.getElementById("errBar").style.display = "block";
    document.getElementById("errBar").textContent = "无法连接本机看板服务: " + e;
  }
}

async function forceRefresh() {
  await fetch("/api/refresh", { method: "POST" });
  setTimeout(fetchStatus, 1200);
}

fetchStatus();
setInterval(fetchStatus, 5000);
</script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        return  # Keep terminal clean

    def do_HEAD(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()

    def do_GET(self):
        if self.path == "/" or self.path.startswith("/?"):
            body = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path.startswith("/api/status"):
            with STATE_LOCK:
                body = json.dumps(STATE, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path.startswith("/api/refresh"):
            trigger_immediate_refresh()
            body = b'{"ok":true}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_error(404)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--interval", type=int, default=15, help="Seconds between pushed frames over persistent rssh")
    args = ap.parse_args()

    t = threading.Thread(target=stream_loop, args=(args.interval,), daemon=True)
    t.start()

    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"[IME V4 Dashboard] Running at http://{args.host}:{args.port} (persistent rssh stream every {args.interval}s)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()

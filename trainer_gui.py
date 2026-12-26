#!/usr/bin/env python3
"""trainer_gui.py - Zero-VRAM, zero-GPU web GUI to configure, launch, and monitor Aletheia.

Runs purely on CPU using Python's standard library (http.server + subprocess).
Never imports torch or initializes a CUDA context, so it consumes 0 bytes of GPU VRAM
and adds 0 GPU overhead to training runs.

Usage:
    python trainer_gui.py
    python trainer_gui.py --port 8765 --no-browser
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import webbrowser
from collections import deque
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

ROOT_DIR = Path(__file__).resolve().parent


def query_gpu_smi() -> List[Dict[str, Any]]:
    """Query GPU stats via nvidia-smi without creating a CUDA context (0 VRAM)."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw,power.limit",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2.0,
        )
    except Exception:
        return []
    gpus: List[Dict[str, Any]] = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 8:
            continue
        gpus.append({
            "index": parts[0],
            "name": parts[1],
            "mem_used_mb": _safe_float(parts[2]),
            "mem_total_mb": _safe_float(parts[3]),
            "util_pct": _safe_float(parts[4]),
            "temp_c": _safe_float(parts[5]),
            "power_w": _safe_float(parts[6]),
            "power_cap_w": _safe_float(parts[7]),
        })
    return gpus


def _safe_float(val: str) -> Optional[float]:
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def list_data_dirs() -> List[str]:
    """Return prepared dataset directories under data/."""
    data_root = ROOT_DIR / "data"
    if not data_root.is_dir():
        return ["data/pretrain"]
    dirs = []
    for entry in sorted(data_root.iterdir()):
        if entry.is_dir() and (entry / "meta.json").is_file():
            dirs.append(f"data/{entry.name}")
    return dirs or ["data/pretrain"]


def list_checkpoints(ckpt_dir: str) -> List[Dict[str, Any]]:
    """List .pt checkpoint files in ckpt_dir."""
    p = ROOT_DIR / ckpt_dir
    if not p.is_dir():
        return []
    items = []
    for f in sorted(p.glob("*.pt"), key=lambda q: q.stat().st_mtime, reverse=True):
        st = f.stat()
        items.append({
            "name": f.name,
            "size_mb": round(st.st_size / (1024 * 1024), 1),
            "mtime": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(st.st_mtime)),
        })
    return items


def read_train_log(ckpt_dir: str, limit: int = 400) -> Dict[str, Any]:
    """Tail <ckpt-dir>/train_log.jsonl for metrics and events."""
    log_path = ROOT_DIR / ckpt_dir / "train_log.jsonl"
    if not log_path.is_file():
        return {"records": [], "events": []}
    records: List[Dict[str, Any]] = []
    events: List[Dict[str, Any]] = []
    try:
        with open(log_path, "r", encoding="utf-8") as f:
            lines = deque(f, maxlen=limit * 2)
        for line in lines:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "event" in rec:
                events.append(rec)
            elif "step" in rec:
                records.append(rec)
    except OSError:
        return {"records": [], "events": []}
    return {"records": records[-limit:], "events": events[-50:]}


class TrainerManager:
    """Thread-safe subprocess manager for train.py (0 VRAM, 0 GPU)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._proc: Optional[subprocess.Popen[str]] = None
        self._cmd: List[str] = []
        self._ckpt_dir: str = "checkpoints/pretrain"
        self._mode: str = "idle"
        self._started_at: Optional[float] = None
        self._exit_code: Optional[int] = None
        self._logs: deque[str] = deque(maxlen=400)

    def status(self) -> Dict[str, Any]:
        with self._lock:
            running = self._proc is not None and self._proc.poll() is None
            if self._proc is not None and not running and self._exit_code is None:
                self._exit_code = self._proc.returncode
            return {
                "running": running,
                "pid": self._proc.pid if running and self._proc else None,
                "mode": self._mode if running else "idle",
                "cmd": " ".join(self._cmd),
                "ckpt_dir": self._ckpt_dir,
                "started_at": self._started_at,
                "exit_code": self._exit_code,
                "logs": list(self._logs),
            }

    def build_command(self, cfg: Dict[str, Any], bench_only: bool = False) -> List[str]:
        cmd = [sys.executable, "train.py", "--no-dashboard"]
        cmd += ["--preset", str(cfg.get("preset", "350m"))]
        cmd += ["--data-dir", str(cfg.get("data_dir", "data/pretrain"))]
        if not bench_only:
            cmd += ["--ckpt-dir", str(cfg.get("ckpt_dir", "checkpoints/pretrain"))]
        if cfg.get("resume") and not bench_only:
            cmd.append("--resume")
        if cfg.get("optimizer") and cfg["optimizer"] != "auto":
            cmd += ["--optimizer", str(cfg["optimizer"])]
        if cfg.get("weight_dtype") and cfg["weight_dtype"] != "auto":
            cmd += ["--weight-dtype", str(cfg["weight_dtype"])]
        if cfg.get("checkpoint") and cfg["checkpoint"] != "auto":
            cmd += ["--checkpoint", str(cfg["checkpoint"])]
        if cfg.get("block_size"):
            cmd += ["--block-size", str(int(cfg["block_size"]))]
        if cfg.get("batch_size"):
            cmd += ["--batch-size", str(int(cfg["batch_size"]))]
        if cfg.get("accum_steps"):
            cmd += ["--accum-steps", str(int(cfg["accum_steps"]))]
        if cfg.get("lr"):
            cmd += ["--lr", str(float(cfg["lr"]))]
        if cfg.get("lr_schedule"):
            cmd += ["--lr-schedule", str(cfg["lr_schedule"])]
        if cfg.get("ema_decay") and float(cfg["ema_decay"]) > 0:
            cmd += ["--ema-decay", str(float(cfg["ema_decay"]))]
        if cfg.get("fused_kernels") and cfg["fused_kernels"] != "off":
            cmd += ["--fused-kernels", str(cfg["fused_kernels"])]
        if cfg.get("fused_ce"):
            cmd.append("--fused-ce")
        if cfg.get("fuse_mlp"):
            cmd.append("--fuse-mlp")
        if cfg.get("fp8_cached"):
            cmd.append("--fp8-cached")
        compile_opt = cfg.get("compile", "auto")
        if compile_opt == "on":
            cmd.append("--compile")
        elif compile_opt == "off":
            cmd.append("--no-compile")
        if bench_only:
            cmd += ["--bench-current", "--bench-profile"]
        else:
            if cfg.get("max_steps") and int(cfg["max_steps"]) > 0:
                cmd += ["--max-steps", str(int(cfg["max_steps"]))]
            elif cfg.get("tokens") and float(cfg["tokens"]) > 0:
                cmd += ["--tokens", str(float(cfg["tokens"]))]
            if cfg.get("eval_every") is not None and str(cfg["eval_every"]).strip() != "":
                cmd += ["--eval-every", str(int(cfg["eval_every"]))]
            if cfg.get("save_minutes") is not None and str(cfg["save_minutes"]).strip() != "":
                cmd += ["--save-minutes", str(float(cfg["save_minutes"]))]
        return cmd

    def start(self, cfg: Dict[str, Any], bench_only: bool = False) -> Dict[str, Any]:
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                return {"ok": False, "error": "A training or benchmark process is already running."}
            cmd = self.build_command(cfg, bench_only=bench_only)
            ckpt_dir = str(cfg.get("ckpt_dir", "checkpoints/pretrain"))
            self._ckpt_dir = ckpt_dir
            self._cmd = cmd
            self._mode = "bench" if bench_only else "train"
            self._started_at = time.time()
            self._exit_code = None
            self._logs.clear()
            self._logs.append(f"$ {' '.join(cmd)}")

            env = os.environ.copy()
            env.setdefault("PYTHONUNBUFFERED", "1")
            self._proc = subprocess.Popen(
                cmd,
                cwd=str(ROOT_DIR),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                env=env,
            )
            t = threading.Thread(target=self._reader, args=(self._proc,), daemon=True)
            t.start()
            return {"ok": True, "pid": self._proc.pid, "cmd": " ".join(cmd)}

    def _reader(self, proc: subprocess.Popen[str]) -> None:
        assert proc.stdout is not None
        try:
            for line in proc.stdout:
                with self._lock:
                    self._logs.append(line.rstrip("\n"))
        finally:
            code = proc.wait()
            with self._lock:
                self._exit_code = code
                self._logs.append(f"[gui] process exited with code {code}")

    def pause_graceful(self) -> Dict[str, Any]:
        with self._lock:
            running = self._proc is not None and self._proc.poll() is None
            if not running:
                return {"ok": False, "error": "No running trainer process."}
            pause_file = ROOT_DIR / self._ckpt_dir / "PAUSE"
            pause_file.parent.mkdir(parents=True, exist_ok=True)
            pause_file.write_text("pause requested via trainer_gui\n", encoding="utf-8")
            self._logs.append(f"[gui] wrote {pause_file} — trainer will save and exit after current step.")
            return {"ok": True}

    def stop_sigint(self) -> Dict[str, Any]:
        with self._lock:
            if self._proc is None or self._proc.poll() is not None:
                return {"ok": False, "error": "No running trainer process."}
            if sys.platform == "win32":
                self._proc.terminate()
            else:
                self._proc.send_signal(signal.SIGINT)
            self._logs.append("[gui] sent stop signal — waiting for clean exit...")
            return {"ok": True}


HTML_PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Aletheia Trainer Studio (0 VRAM GUI)</title>
<style>
  :root {
    --bg: #0b0f0c; --panel: #111713; --border: #1e2d22; --ink: #e5f3e8;
    --muted: #7f9a86; --accent: #3ddc68; --accent2: #98f5b1; --warn: #f2b84b; --err: #f05a5a;
    --mono: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  }
  * { box-sizing: border-box; }
  body { margin: 0; background: var(--bg); color: var(--ink); font-family: system-ui, -apple-system, sans-serif; font-size: 14px; }
  header { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px;
           padding: 12px 20px; border-bottom: 1px solid var(--border); background: #0d130f; }
  .brand { font-weight: 700; letter-spacing: .06em; color: var(--accent2); font-size: 15px; }
  .badge { font-family: var(--mono); font-size: 12px; padding: 4px 8px; border-radius: 6px;
           background: #162219; border: 1px solid var(--border); color: var(--muted); }
  .badge.live { color: var(--accent); border-color: #295936; }
  .grid { display: grid; grid-template-columns: 360px 1fr; gap: 16px; padding: 16px 20px; max-width: 1480px; margin: 0 auto; }
  @media (max-width: 980px) { .grid { grid-template-columns: 1fr; } }
  .card { background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; }
  .card h2 { margin: 0 0 12px; font-size: 13px; text-transform: uppercase; letter-spacing: .08em; color: var(--accent2); }
  .form-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }
  .full { grid-column: 1 / -1; }
  label { display: block; font-size: 11px; color: var(--muted); margin-bottom: 4px; }
  input, select { width: 100%; background: #0b100c; color: var(--ink); border: 1px solid var(--border);
                  border-radius: 6px; padding: 7px 8px; font-family: var(--mono); font-size: 12px; }
  .checks { display: flex; flex-wrap: wrap; gap: 10px; margin-top: 4px; }
  .chk { display: flex; align-items: center; gap: 6px; font-size: 12px; color: var(--ink); cursor: pointer; }
  .chk input { width: auto; }
  .btns { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 14px; }
  button { cursor: pointer; border: 1px solid var(--border); border-radius: 7px; padding: 8px 12px;
           font-weight: 600; font-size: 12px; background: #162219; color: var(--ink); }
  button.primary { background: #1c4a29; border-color: #2e7d45; color: var(--accent2); }
  button.warn { background: #332712; border-color: #6b4f1b; color: var(--warn); }
  button.danger { background: #351616; border-color: #702929; color: var(--err); }
  button:disabled { opacity: .45; cursor: not-allowed; }
  .kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(140px, 1fr)); gap: 10px; margin-bottom: 14px; }
  .kpi { background: #0d130f; border: 1px solid var(--border); border-radius: 8px; padding: 10px 12px; }
  .kpi .k { font-size: 11px; color: var(--muted); }
  .kpi .v { font-family: var(--mono); font-size: 18px; font-weight: 700; color: var(--accent2); margin-top: 2px; }
  svg { width: 100%; height: 190px; background: #0a0e0b; border: 1px solid var(--border); border-radius: 8px; display: block; }
  pre { margin: 0; background: #090d0a; border: 1px solid var(--border); border-radius: 8px; padding: 10px 12px;
        font-family: var(--mono); font-size: 11.5px; line-height: 1.45; height: 240px; overflow: auto; color: #c7decb; }
  table { width: 100%; border-collapse: collapse; font-family: var(--mono); font-size: 12px; }
  th, td { text-align: left; padding: 6px 8px; border-bottom: 1px solid var(--border); }
  th { color: var(--muted); font-weight: 600; }
  .stack { display: flex; flex-direction: column; gap: 16px; }
</style>
</head>
<body>
<header>
  <div class="brand">◆ ALETHEIA TRAINER STUDIO <span style="color:var(--muted);font-weight:400;">· 0 VRAM · 0 GPU · 100% Local</span></div>
  <div style="display:flex;gap:8px;flex-wrap:wrap;align-items:center;">
    <span id="gpuBadge" class="badge">GPU: probing…</span>
    <span id="procBadge" class="badge">Status: idle</span>
  </div>
</header>

<div class="grid">
  <div class="card">
    <h2>Run Configuration</h2>
    <div class="form-grid">
      <div><label>Preset</label>
        <select id="preset">
          <option value="tiny">tiny</option><option value="small">small</option>
          <option value="medium">medium</option><option value="287m">287m</option>
          <option value="350m" selected>350m</option><option value="775m">775m</option>
          <option value="2b">2b</option>
        </select>
      </div>
      <div><label>Optimizer</label>
        <select id="optimizer">
          <option value="auto" selected>auto</option>
          <option value="adafactor-sr">adafactor-sr</option>
          <option value="muon">muon</option>
          <option value="adamw">adamw</option>
          <option value="adamw8bit">adamw8bit</option>
          <option value="adafactor">adafactor</option>
        </select>
      </div>
      <div class="full"><label>Data Directory</label><select id="data_dir"></select></div>
      <div class="full"><label>Checkpoint Directory</label><input id="ckpt_dir" value="checkpoints/run1"></div>
      <div><label>Weight Dtype</label>
        <select id="weight_dtype"><option value="auto" selected>auto</option><option value="bf16">bf16</option><option value="fp32">fp32</option></select>
      </div>
      <div><label>Activation Ckpt</label>
        <select id="checkpoint"><option value="auto" selected>auto</option><option value="none">none</option><option value="selective">selective</option><option value="full">full</option></select>
      </div>
      <div><label>Block Size</label><input id="block_size" type="number" placeholder="auto"></div>
      <div><label>Batch Size</label><input id="batch_size" type="number" placeholder="auto"></div>
      <div><label>Accum Steps</label><input id="accum_steps" type="number" placeholder="auto"></div>
      <div><label>Learning Rate</label><input id="lr" type="text" placeholder="auto"></div>
      <div><label>LR Schedule</label>
        <select id="lr_schedule"><option value="cosine" selected>cosine</option><option value="wsd">wsd</option></select>
      </div>
      <div><label>EMA Decay</label><input id="ema_decay" type="number" step="0.0001" value="0"></div>
      <div><label>Fused Kernels</label>
        <select id="fused_kernels"><option value="triton-all" selected>triton-all</option><option value="triton">triton</option><option value="off">off</option></select>
      </div>
      <div><label>torch.compile</label>
        <select id="compile"><option value="auto" selected>auto</option><option value="on">on</option><option value="off">off</option></select>
      </div>
      <div><label>Max Steps (0=auto)</label><input id="max_steps" type="number" value="0"></div>
      <div><label>Eval Every</label><input id="eval_every" type="number" value="500"></div>
      <div class="full checks">
        <label class="chk"><input id="resume" type="checkbox"> Resume</label>
        <label class="chk"><input id="fused_ce" type="checkbox" checked> Fused CE</label>
        <label class="chk"><input id="fuse_mlp" type="checkbox"> Fuse MLP</label>
        <label class="chk"><input id="fp8_cached" type="checkbox"> FP8 Cached</label>
      </div>
    </div>
    <div class="btns">
      <button id="btnStart" class="primary" onclick="startRun(false)">▶ Start Training</button>
      <button id="btnBench" onclick="startRun(true)">⚡ Bench Current</button>
      <button id="btnPause" class="warn" onclick="postAction('/api/pause')" disabled>⏸ Pause Safe</button>
      <button id="btnStop" class="danger" onclick="postAction('/api/stop')" disabled>■ Stop (SIGINT)</button>
    </div>
  </div>

  <div class="stack">
    <div class="card">
      <h2>Live Telemetry</h2>
      <div class="kpis">
        <div class="kpi"><div class="k">Step</div><div class="v" id="kStep">—</div></div>
        <div class="kpi"><div class="k">Train Loss</div><div class="v" id="kLoss">—</div></div>
        <div class="kpi"><div class="k">Best Val</div><div class="v" id="kVal">—</div></div>
        <div class="kpi"><div class="k">Throughput</div><div class="v" id="kTps">—</div></div>
        <div class="kpi"><div class="k">VRAM (Process/Total)</div><div class="v" id="kVram">—</div></div>
        <div class="kpi"><div class="k">ETA</div><div class="v" id="kEta">—</div></div>
      </div>
      <svg id="lossChart" viewBox="0 0 800 190" preserveAspectRatio="none"></svg>
    </div>

    <div class="card">
      <h2>Trainer Console Output</h2>
      <pre id="console"></pre>
    </div>

    <div class="card">
      <h2>Checkpoints in <span id="ckptTitle" style="color:var(--ink);">checkpoints/run1</span></h2>
      <table>
        <thead><tr><th>File</th><th>Size</th><th>Modified</th></tr></thead>
        <tbody id="ckptRows"><tr><td colspan="3" style="color:var(--muted);">No checkpoints yet</td></tr></tbody>
      </table>
    </div>
  </div>
</div>

<script>
const $ = id => document.getElementById(id);

function readConfig() {
  return {
    preset: $("preset").value, optimizer: $("optimizer").value, data_dir: $("data_dir").value,
    ckpt_dir: $("ckpt_dir").value.trim() || "checkpoints/pretrain",
    weight_dtype: $("weight_dtype").value, checkpoint: $("checkpoint").value,
    block_size: $("block_size").value || null, batch_size: $("batch_size").value || null,
    accum_steps: $("accum_steps").value || null, lr: $("lr").value.trim() || null,
    lr_schedule: $("lr_schedule").value, ema_decay: $("ema_decay").value || 0,
    fused_kernels: $("fused_kernels").value, compile: $("compile").value,
    max_steps: $("max_steps").value || 0, eval_every: $("eval_every").value || 500,
    resume: $("resume").checked, fused_ce: $("fused_ce").checked,
    fuse_mlp: $("fuse_mlp").checked, fp8_cached: $("fp8_cached").checked,
  };
}

async function startRun(benchOnly) {
  const res = await fetch(benchOnly ? "/api/bench" : "/api/start", {
    method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(readConfig())
  });
  const data = await res.json();
  if (!data.ok) alert(data.error || "Failed to start");
  refresh();
}

async function postAction(url) {
  const res = await fetch(url, {method: "POST"});
  const data = await res.json();
  if (!data.ok) alert(data.error || "Action failed");
  refresh();
}

function renderChart(records) {
  const svg = $("lossChart");
  if (!records || records.length < 2) {
    svg.innerHTML = '<text x="20" y="98" fill="#5e7a65" font-family="monospace" font-size="13">Waiting for train_log.jsonl points…</text>';
    return;
  }
  const losses = records.map(r => r.loss).filter(v => typeof v === "number");
  const vals = records.filter(r => typeof r.val === "number");
  const all = losses.concat(vals.map(r => r.val));
  const lo = Math.min(...all), hi = Math.max(...all), span = (hi - lo) || 1;
  const W = 800, H = 190, pad = 16;
  const xAt = i => pad + (i / Math.max(1, records.length - 1)) * (W - 2 * pad);
  const yAt = v => H - pad - ((v - lo) / span) * (H - 2 * pad);
  const pts = records.map((r, i) => `${xAt(i).toFixed(1)},${yAt(r.loss).toFixed(1)}`).join(" ");
  let vline = "";
  if (vals.length >= 2) {
    const vpts = records.map((r, i) => typeof r.val === "number" ? `${xAt(i).toFixed(1)},${yAt(r.val).toFixed(1)}` : null).filter(Boolean).join(" ");
    vline = `<polyline fill="none" stroke="#f2b84b" stroke-width="2" points="${vpts}"/>`;
  }
  svg.innerHTML = `
    <polyline fill="none" stroke="#3ddc68" stroke-width="2" points="${pts}"/>
    ${vline}
    <text x="12" y="18" fill="#7f9a86" font-family="monospace" font-size="11">max ${hi.toFixed(3)}</text>
    <text x="12" y="182" fill="#7f9a86" font-family="monospace" font-size="11">min ${lo.toFixed(3)}</text>`;
}

async function initMeta() {
  const res = await fetch("/api/meta");
  const meta = await res.json();
  const sel = $("data_dir");
  sel.innerHTML = meta.data_dirs.map(d => `<option value="${d}">${d}</option>`).join("");
}

async function refresh() {
  const ckpt = encodeURIComponent($("ckpt_dir").value.trim() || "checkpoints/pretrain");
  $("ckptTitle").textContent = $("ckpt_dir").value.trim() || "checkpoints/pretrain";
  const res = await fetch(`/api/state?ckpt_dir=${ckpt}`);
  const st = await res.json();

  if (st.gpus && st.gpus.length) {
    const g = st.gpus[0];
    $("gpuBadge").textContent = `${g.name} · ${(g.mem_used_mb/1024).toFixed(1)}/${(g.mem_total_mb/1024).toFixed(1)} GB · ${g.util_pct ?? 0}% · ${g.temp_c ?? 0}°C`;
  } else {
    $("gpuBadge").textContent = "GPU: nvidia-smi unavailable";
  }

  const p = st.proc;
  $("procBadge").textContent = p.running ? `Running (${p.mode}, PID ${p.pid})` : (p.exit_code !== null ? `Idle (last exit ${p.exit_code})` : "Status: idle");
  $("procBadge").className = "badge" + (p.running ? " live" : "");
  $("btnStart").disabled = p.running;
  $("btnBench").disabled = p.running;
  $("btnPause").disabled = !p.running || p.mode !== "train";
  $("btnStop").disabled = !p.running;

  const con = $("console");
  const atBottom = con.scrollTop + con.clientHeight >= con.scrollHeight - 24;
  con.textContent = (p.logs || []).join("\n");
  if (atBottom) con.scrollTop = con.scrollHeight;

  const recs = st.log.records || [];
  if (recs.length) {
    const last = recs[recs.length - 1];
    $("kStep").textContent = last.step ?? "—";
    $("kLoss").textContent = typeof last.loss === "number" ? last.loss.toFixed(4) : "—";
    $("kVal").textContent = typeof last.best === "number" ? last.best.toFixed(4) : "—";
    $("kTps").textContent = last.tok_s ? `${(last.tok_s/1000).toFixed(1)}k/s` : "—";
    $("kVram").textContent = last.vram_gb ? `${last.vram_gb.toFixed(2)} GB` : "—";
    if (typeof last.eta_sec === "number") {
      const s = Math.max(0, Math.round(last.eta_sec));
      $("kEta").textContent = `${Math.floor(s/3600)}h ${String(Math.floor((s%3600)/60)).padStart(2,"0")}m`;
    }
  }
  renderChart(recs);

  const rows = st.checkpoints || [];
  $("ckptRows").innerHTML = rows.length
    ? rows.map(c => `<tr><td>${c.name}</td><td>${c.size_mb} MB</td><td>${c.mtime}</td></tr>`).join("")
    : '<tr><td colspan="3" style="color:var(--muted);">No checkpoints yet</td></tr>';
}

initMeta().then(refresh);
setInterval(refresh, 1500);
</script>
</body>
</html>
"""


def make_handler(manager: TrainerManager):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(self, payload: Any, status: int = HTTPStatus.OK) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> Dict[str, Any]:
            n = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(n) if n > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path == "/":
                body = HTML_PAGE.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if parsed.path == "/api/meta":
                self._send_json({"data_dirs": list_data_dirs()})
                return
            if parsed.path == "/api/state":
                from urllib.parse import parse_qs
                qs = parse_qs(parsed.query)
                proc = manager.status()
                ckpt_dir = qs.get("ckpt_dir", [proc["ckpt_dir"]])[0]
                self._send_json({
                    "gpus": query_gpu_smi(),
                    "proc": proc,
                    "log": read_train_log(ckpt_dir),
                    "checkpoints": list_checkpoints(ckpt_dir),
                })
                return
            self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            if self.path == "/api/start":
                self._send_json(manager.start(self._read_json(), bench_only=False))
                return
            if self.path == "/api/bench":
                self._send_json(manager.start(self._read_json(), bench_only=True))
                return
            if self.path == "/api/pause":
                self._send_json(manager.pause_graceful())
                return
            if self.path == "/api/stop":
                self._send_json(manager.stop_sigint())
                return
            self.send_error(HTTPStatus.NOT_FOUND)

    return Handler


def _find_browser_exe(names: tuple[str, ...], win_paths: tuple[str, ...]) -> Optional[str]:
    for name in names:
        exe = shutil.which(name)
        if exe:
            return exe
    if sys.platform == "win32":
        for raw in win_paths:
            expanded = os.path.expandvars(raw)
            if os.path.isfile(expanded):
                return expanded
    return None


def open_low_usage_browser(url: str) -> None:
    """Open url in a minimal, GPU-disabled browser window (Linux, Windows, macOS)."""
    tmp_root = Path(tempfile.gettempdir())
    chromium_exe = _find_browser_exe(
        ("chromium", "chromium-browser", "google-chrome", "chrome", "msedge", "brave-browser", "brave"),
        (
            r"%ProgramFiles(x86)%\Microsoft\Edge\Application\msedge.exe",
            r"%ProgramFiles%\Microsoft\Edge\Application\msedge.exe",
            r"%ProgramFiles%\Google\Chrome\Application\chrome.exe",
            r"%LocalAppData%\Google\Chrome\Application\chrome.exe",
            r"%ProgramFiles%\BraveSoftware\Brave-Browser\Application\brave.exe",
        ),
    )
    if chromium_exe:
        profile = tmp_root / "aletheia-chromium-gui"
        subprocess.Popen(
            [
                chromium_exe,
                f"--app={url}",
                f"--user-data-dir={profile}",
                "--disable-gpu",
                "--disable-extensions",
                "--no-first-run",
                "--no-default-browser-check",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return

    ff = _find_browser_exe(
        ("firefox",),
        (
            r"%ProgramFiles%\Mozilla Firefox\firefox.exe",
            r"%ProgramFiles(x86)%\Mozilla Firefox\firefox.exe",
        ),
    )
    if ff:
        profile = tmp_root / "aletheia-firefox-gui"
        profile.mkdir(parents=True, exist_ok=True)
        (profile / "user.js").write_text(
            'user_pref("layers.acceleration.disabled", true);\n'
            'user_pref("gfx.webrender.software", true);\n'
            'user_pref("webgl.disabled", true);\n'
            'user_pref("browser.startup.homepage_override.mstone", "ignore");\n'
            'user_pref("datareporting.policy.dataSubmissionEnabled", false);\n',
            encoding="utf-8",
        )
        env = os.environ.copy()
        env["MOZ_ACCELERATION"] = "0"
        subprocess.Popen(
            [ff, "--no-remote", "--profile", str(profile), "--new-window", url],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return

    webbrowser.open(url)


def main() -> None:
    ap = argparse.ArgumentParser(description="Zero-VRAM, zero-GPU web studio for Aletheia.")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true",
                    help="do not launch any browser automatically (prints the local URL only)")
    ap.add_argument("--no-browser-check", action="store_true",
                    help="privacy mode: do not scan installed browsers; use OS default or print URL")
    ap.add_argument("--default-browser", action="store_true",
                    help="open in your normal browser instead of the GPU-disabled isolated window")
    args = ap.parse_args()

    manager = TrainerManager()
    server = ThreadingHTTPServer((args.host, args.port), make_handler(manager))
    url = f"http://{args.host}:{args.port}/"
    print(f"[gui] Aletheia Trainer Studio running at {url} (0 VRAM, 0 GPU, 100% local)", flush=True)
    if not args.no_browser:
        if args.no_browser_check or args.default_browser:
            opener = lambda: webbrowser.open(url)
        else:
            opener = lambda: open_low_usage_browser(url)
        threading.Timer(0.4, opener).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[gui] shutting down.", flush=True)
        server.shutdown()


if __name__ == "__main__":
    main()

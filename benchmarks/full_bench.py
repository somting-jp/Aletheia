"""full_bench.py - ~20-minute full-trainer exposure benchmark for Lyra/Aletheia.

Saves complete human-readable report to bench_report.txt and structured JSON to bench_report.json.
Measures:
  1) GPU info, unlock check (burst + 15s sustained power-throttled GEMM ceiling)
  2) Full train.py matrix (fwd+loss+bwd+clip+opt on real data, catches OOM/errors cleanly)
  3) Deep CUDA kernel breakdown (grouped by GEMM, SwiGLU, RMSNorm, Attention, Loss/CE, Copy/Other)
  4) Ranked leaderboard with TFLOPS, MFU vs unlocked 93.8 TF & sustained GEMM ceiling, and 7.16B ETA
"""
import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

PY_BIN = sys.executable
DATA_DIR = "data/pretrain-smollm"
OUT_TXT = Path("benchmark-results/frontier-4060ti/bench_report.txt")
OUT_JSON = Path("benchmark-results/frontier-4060ti/bench_report.json")
TOTAL_TRAIN_TOKENS = 7_164_191_974
RAW_UNLOCKED_TF = 93.8

BENCH_RE = re.compile(
    r"\[bench\]\s+([\d,]+)\s+tokens/s,\s+([\d.]+)\s+s/step,\s+"
    r"peak allocated\s+([\d.]+)\s+GB,\s+peak reserved\s+([\d.]+)\s+GB"
)
PROF_RE = re.compile(
    r"\[bench-profile\].*?(\{.*\})"
)

PARAM_EST = {"350m": 350.8e6, "287m": 287.4e6}
LAYER_EST = {"350m": 26, "287m": 24}
EMBD_EST = {"350m": 1024, "287m": 1024}

CASES = [
    # 350m matrix (b8x16 = 65,536 tok/step apples-to-apples)
    ("350m_chunked_fusemlp_b8x16",    "350m", 512, 8,  16, "adafactor-sr", "none", "chunked",        True,  True,  "default",                  "step", False, 2, 6),
    ("350m_chunked_unfused_b8x16",    "350m", 512, 8,  16, "adafactor-sr", "none", "chunked",        False, True,  "default",                  "step", False, 2, 6),
    ("350m_cce_fusemlp_b8x16",        "350m", 512, 8,  16, "adafactor-sr", "none", "cce",            True,  True,  "default",                  "step", False, 2, 6),
    ("350m_cce_unfused_b8x16",        "350m", 512, 8,  16, "adafactor-sr", "none", "cce",            False, True,  "default",                  "step", False, 2, 8),
    ("350m_fusedce_unfused_b8x16",    "350m", 512, 8,  16, "adafactor-sr", "none", "fused-ce",       False, True,  "default",                  "step", False, 2, 6),
    ("350m_linchunk_unfused_b8x16",   "350m", 512, 8,  16, "adafactor-sr", "none", "linear-chunked", False, True,  "default",                  "step", False, 2, 6),
    ("350m_cce_unfused_b10x12",       "350m", 512, 10, 12, "adafactor-sr", "none", "cce",            False, True,  "default",                  "step", False, 2, 6),
    ("350m_cce_unfused_b12x10",       "350m", 512, 12, 10, "adafactor-sr", "none", "cce",            False, True,  "default",                  "step", False, 2, 6),
    ("350m_cce_unfused_b8x32",        "350m", 512, 8,  32, "adafactor-sr", "none", "cce",            False, True,  "default",                  "step", False, 2, 4),
    ("350m_cce_unfused_nanlog_b8x16", "350m", 512, 8,  16, "adafactor-sr", "none", "cce",            False, True,  "default",                  "log",  False, 2, 6),
    ("350m_cce_unfused_maxauto",      "350m", 512, 8,  16, "adafactor-sr", "none", "cce",            False, True,  "max-autotune-no-cudagraphs","step", False, 2, 6),
    ("350m_cce_unfused_eager",        "350m", 512, 8,  16, "adafactor-sr", "none", "cce",            False, False, "default",                  "step", False, 2, 4),
    ("350m_cce_unfused_muon",         "350m", 512, 8,  16, "muon",         "none", "cce",            False, True,  "default",                  "step", False, 2, 6),
    ("350m_cce_unfused_torchadaf",    "350m", 512, 8,  16, "adafactor",    "none", "cce",            False, True,  "default",                  "step", False, 2, 6),
    # 287m matrix
    ("287m_chunked_fusemlp_b8x16",    "287m", 512, 8,  16, "adafactor-sr", "none", "chunked",        True,  True,  "default",                  "step", False, 2, 6),
    ("287m_chunked_unfused_b8x16",    "287m", 512, 8,  16, "adafactor-sr", "none", "chunked",        False, True,  "default",                  "step", False, 2, 6),
    ("287m_cce_unfused_b8x16",        "287m", 512, 8,  16, "adafactor-sr", "none", "cce",            False, True,  "default",                  "step", False, 2, 8),
    ("287m_cce_unfused_b10x12",       "287m", 512, 10, 12, "adafactor-sr", "none", "cce",            False, True,  "default",                  "step", False, 2, 6),
    ("287m_cce_unfused_b12x10",       "287m", 512, 12, 10, "adafactor-sr", "none", "cce",            False, True,  "default",                  "step", False, 2, 6),
    # Context length scaling (350m, cce, unfused)
    ("350m_ctx2048_b2x8_ckptfull",    "350m", 2048, 2, 8,  "adafactor-sr", "full", "cce",            False, True,  "default",                  "step", False, 2, 4),
    ("350m_ctx4096_b1x8_ckptfull",    "350m", 4096, 1, 8,  "adafactor-sr", "full", "cce",            False, True,  "default",                  "step", False, 2, 4),
    ("350m_ctx16384_b1x4_offload",    "350m", 16384,1, 4,  "adafactor-sr", "full", "cce",            False, True,  "default",                  "step", True,  1, 2),
]

log_lines = []


def emit(line=""):
    print(line, flush=True)
    log_lines.append(line)


class GpuSampler:
    def __init__(self, interval=0.5):
        self.interval = interval
        self.samples = []
        self._stop = threading.Event()
        self._thr = threading.Thread(target=self._loop, daemon=True)

    def _loop(self):
        while not self._stop.is_set():
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=power.draw,clocks.sm,temperature.gpu,utilization.gpu", "--format=csv,noheader,nounits"],
                    stderr=subprocess.DEVNULL, text=True, timeout=2,
                ).strip()
                parts = [p.strip() for p in out.split(",")]
                if len(parts) == 4:
                    self.samples.append(tuple(float(x) for x in parts))
            except Exception:
                pass
            self._stop.wait(self.interval)

    def __enter__(self):
        self._thr.start()
        return self

    def __exit__(self, *args):
        self._stop.set()
        self._thr.join(timeout=2)

    def summary(self):
        if not self.samples:
            return None
        pw = [s[0] for s in self.samples]
        ck = [s[1] for s in self.samples]
        tp = [s[2] for s in self.samples]
        ut = [s[3] for s in self.samples]
        return {
            "power_avg_w": round(sum(pw) / len(pw), 1),
            "power_max_w": round(max(pw), 1),
            "clock_avg_mhz": round(sum(ck) / len(ck)),
            "clock_min_mhz": round(min(ck)),
            "temp_max_c": round(max(tp), 1),
            "util_avg_pct": round(sum(ut) / len(ut), 1),
        }


def run_env_and_gemm():
    emit("=" * 92)
    emit("PHASE 1: ENVIRONMENT & UNLOCKED GEMM CEILING CHECK")
    emit("=" * 92)
    env_code = r"""
import json, subprocess, time, torch
info = {
    "torch": torch.__version__,
    "cuda": torch.version.cuda,
    "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    "vram_gb": round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2) if torch.cuda.is_available() else 0,
}
for pkg in ("triton", "cut_cross_entropy", "liger_kernel", "flash_attn", "bitsandbytes"):
    try:
        m = __import__(pkg)
        info[pkg] = getattr(m, "__version__", "installed")
    except Exception:
        info[pkg] = None
try:
    info["power_limit_w"] = float(subprocess.check_output(
        ["nvidia-smi", "--query-gpu=power.limit", "--format=csv,noheader,nounits"], text=True
    ).strip())
    info["driver"] = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
    ).strip()
except Exception:
    pass

gemms = {}
if torch.cuda.is_available():
    for (m, k, n) in [(4096, 1024, 3328), (4096, 3328, 1024), (4096, 1024, 16384), (4096, 4096, 4096)]:
        a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(k, n, device="cuda", dtype=torch.bfloat16)
        for _ in range(15): _ = a @ b
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        iters = 60
        for _ in range(iters): _ = a @ b
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) / iters
        gemms[f"{m}x{k}x{n}"] = {"tflops": round(2 * m * k * n / dt / 1e12, 2), "ms": round(dt * 1e3, 3)}
    # 15s sustained power-throttled GEMM burn
    a = torch.randn(4096, 1024, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(1024, 3328, device="cuda", dtype=torch.bfloat16)
    t0 = time.time(); it = 0
    while time.time() - t0 < 15.0:
        _ = a @ b; it += 1
    torch.cuda.synchronize()
    dt = time.time() - t0
    gemms["sustained_15s_4096x1024x3328"] = {
        "tflops": round(2 * 4096 * 1024 * 3328 * it / dt / 1e12, 2),
        "iters": it,
    }
print("ENV_JSON:" + json.dumps({"info": info, "gemms": gemms}))
"""
    with GpuSampler(0.5) as gs:
        p = subprocess.run([PY_BIN, "-c", env_code], capture_output=True, text=True)
    gpu_stats = gs.summary()
    if p.returncode != 0:
        emit("ENV CHECK FAILED:\n" + p.stderr[-1500:])
        return {}, 60.1
    data = {}
    for line in p.stdout.splitlines():
        if line.startswith("ENV_JSON:"):
            data = json.loads(line[len("ENV_JSON:"):])
    data["sustained_gpu_telemetry"] = gpu_stats
    emit(json.dumps(data, indent=2))
    sustained_tf = data.get("gemms", {}).get("sustained_15s_4096x1024x3328", {}).get("tflops", 60.1)
    return data, sustained_tf


def run_case(case, sustained_tf):
    (name, preset, block, bs, accum, opt, ckpt, loss_bk, fuse_mlp,
     compile_on, compile_mode, nan_check, offload, warm, steps) = case
    cmd = [
        PY_BIN, "train.py",
        "--preset", preset, "--data-dir", DATA_DIR,
        "--block-size", str(block), "--batch-size", str(bs), "--accum-steps", str(accum),
        "--weight-dtype", "bf16", "--optimizer", opt,
        "--checkpoint", ckpt, "--loss-backend", loss_bk,
        "--nan-check", nan_check,
        "--compile-mode", compile_mode,
        "--bench-current", "--bench-profile",
        "--bench-warmup", str(warm), "--bench-steps", str(steps),
    ]
    if fuse_mlp:
        cmd.append("--fuse-mlp")
    cmd.append("--compile" if compile_on else "--no-compile")
    if offload:
        cmd.append("--offload-activations")

    emit(f"\n--- [{name}] preset={preset} ctx={block} b{bs}x{accum} opt={opt} ckpt={ckpt} loss={loss_bk} fuse={fuse_mlp} compile={compile_on}({compile_mode}) nan={nan_check} offload={offload} ---")
    t0 = time.time()
    with GpuSampler(0.5) as gs:
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=420)
            out = proc.stdout + "\n" + proc.stderr
            rc = proc.returncode
        except subprocess.TimeoutExpired:
            out = "TIMEOUT (420s)"
            rc = -1
    wall = round(time.time() - t0, 1)
    tele = gs.summary()

    rec = {
        "name": name, "preset": preset, "block_size": block,
        "batch_size": bs, "accum_steps": accum, "tok_per_step": bs * block * accum,
        "optimizer": opt, "checkpoint": ckpt, "loss_backend": loss_bk,
        "fuse_mlp": fuse_mlp, "compile": compile_on, "compile_mode": compile_mode,
        "nan_check": nan_check, "offload": offload, "wall_s": wall,
        "status": "ok", "telemetry": tele,
    }
    mb = BENCH_RE.search(out)
    mp = PROF_RE.search(out)
    if rc == 0 and mb:
        tps = int(mb.group(1).replace(",", ""))
        s_step = float(mb.group(2))
        alloc = float(mb.group(3))
        resv = float(mb.group(4))
        params = PARAM_EST[preset]
        nl = LAYER_EST[preset]
        ne = EMBD_EST[preset]
        fpt_6n = 6.0 * params
        fpt_full = fpt_6n + 6.0 * nl * block * ne
        tf_6n = fpt_6n * tps / 1e12
        tf_full = fpt_full * tps / 1e12
        eta_h = TOTAL_TRAIN_TOKENS / max(tps, 1) / 3600.0
        stages = json.loads(mp.group(1)) if mp else {}
        rec.update({
            "tok_s": tps, "s_per_step": s_step,
            "peak_alloc_gb": alloc, "peak_resv_gb": resv,
            "tflops_6nd": round(tf_6n, 2), "tflops_incl_attn": round(tf_full, 2),
            "mfu_raw_93_8_pct": round(100.0 * tf_full / RAW_UNLOCKED_TF, 1),
            "eff_vs_sustained_pct": round(100.0 * tf_full / max(sustained_tf, 1.0), 1),
            "eta_7_16b_hours": round(eta_h, 1),
            "stages_ms": stages,
        })
        st_str = " ".join(f"{k}={v:.1f}ms" for k, v in sorted(stages.items()))
        t_str = f" | {tele['power_avg_w']}W {tele['clock_avg_mhz']}MHz {tele['temp_max_c']}C" if tele else ""
        emit(f"  OK  {tps:,} tok/s | {s_step:.3f}s/step | {tf_full:.1f} TF ({rec['mfu_raw_93_8_pct']}% raw / {rec['eff_vs_sustained_pct']}% vs {sustained_tf:.1f}TF) | {alloc:.2f}/{resv:.2f} GB | 7.16B={eta_h:.1f}h{t_str}")
        if st_str:
            emit(f"      stages: {st_str}")
    else:
        reason = "OOM" if "OutOfMemoryError" in out or "out of memory" in out.lower() else ("TIMEOUT" if rc == -1 else f"ERR(rc={rc})")
        rec["status"] = reason
        tail = [l.strip() for l in out.splitlines() if l.strip()][-4:]
        rec["error_tail"] = tail
        emit(f"  {reason} ({wall}s): {' | '.join(tail)[:220]}")
    return rec


def run_kernel_profile(label, preset, fuse_mlp, loss_bk, compile_on=True):
    emit("\n" + "=" * 92)
    emit(f"PHASE 3: DEEP CUDA KERNEL PROFILE ({label})")
    emit("=" * 92)
    prof_code = f"""
import json, torch
from model import GPT, GPTConfig, PRESETS
torch.backends.cuda.matmul.allow_tf32 = True
cfg = GPTConfig(**PRESETS[{preset!r}], vocab_size=16384, block_size=512,
              fuse_mlp={fuse_mlp!r}, loss_backend={loss_bk!r})
m = GPT(cfg).to("cuda", dtype=torch.bfloat16)
fn = torch.compile(m) if {compile_on!r} else m
x = torch.randint(0, 16384, (8, 512), device="cuda")
y = torch.randint(0, 16384, (8, 512), device="cuda")
for _ in range(5):
    with torch.autocast("cuda", dtype=torch.bfloat16): _, loss = fn(x, y)
    loss.backward(); m.zero_grad(set_to_none=True)
torch.cuda.synchronize()
with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
    with torch.autocast("cuda", dtype=torch.bfloat16): _, loss = fn(x, y)
    loss.backward()
torch.cuda.synchronize()
rows = []
for evt in prof.key_averages():
    t_us = getattr(evt, "self_device_time_total", None)
    if t_us is None:
        t_us = getattr(evt, "self_cuda_time_total", 0.0)
    if t_us > 0:
        rows.append({{"name": evt.key, "ms": t_us / 1e3, "calls": evt.count}})
rows.sort(key=lambda r: r["ms"], reverse=True)
total_ms = sum(r["ms"] for r in rows)
cats = {{"GEMM/Matmul": 0.0, "SwiGLU/MLP": 0.0, "RMSNorm": 0.0, "FlashAttn/SDPA": 0.0, "Loss/CE/CCE": 0.0, "RoPE/Pos": 0.0, "Copy/Cast/Layout": 0.0, "Other": 0.0}}
for r in rows:
    n = r["name"].lower()
    if "flash" in n or "fmha" in n or "attention" in n:
        c = "FlashAttn/SDPA"
    elif "norm_rope" in n:
        c = "RoPE/Pos"
    elif "rms_norm" in n or "rmsnorm" in n:
        c = "RMSNorm"
    elif "silu" in n or "swiglu" in n:
        c = "SwiGLU/MLP"
    elif any(k in n for k in ("gemm", "cutlass", "cublas", "s1688", "s16816")):
        c = "GEMM/Matmul"
    elif any(k in n for k in ("cross_entropy", "cce", "nll", "logsumexp", "softmax", "fused_ce")):
        c = "Loss/CE/CCE"
    elif "cos" in n or "sin" in n or "rope" in n:
        c = "RoPE/Pos"
    elif any(k in n for k in ("copy", "cat", "transpose", "permute", "elementwise", "index", "embedding")):
        c = "Copy/Cast/Layout"
    else:
        c = "Other"
    cats[c] += r["ms"]
print("PROF_JSON:" + json.dumps({{"total_ms": round(total_ms, 3), "cats": {{k: round(v, 3) for k, v in cats.items()}}, "top25": [{{**r, "ms": round(r["ms"], 3)}} for r in rows[:25]]}}))
"""
    with GpuSampler(0.5) as gs:
        p = subprocess.run([PY_BIN, "-c", prof_code], capture_output=True, text=True, timeout=300)
    tele = gs.summary()
    if p.returncode != 0:
        emit(f"PROFILE FAILED: {p.stderr[-800:]}")
        return {"status": "error", "stderr": p.stderr[-800:]}
    data = {}
    for line in p.stdout.splitlines():
        if line.startswith("PROF_JSON:"):
            data = json.loads(line[len("PROF_JSON:"):])
    data["telemetry"] = tele
    tot = max(data.get("total_ms", 1.0), 1e-6)
    emit(f"Total CUDA kernel time (1 microbatch b8x512 = 4,096 tok): {tot:.2f} ms  (pure fwd+bwd={4096/(tot/1e3):,.0f} tok/s)")
    if tele:
        emit(f"Telemetry: {tele}")
    emit("\nCategory breakdown:")
    for k, v in sorted(data.get("cats", {}).items(), key=lambda kv: kv[1], reverse=True):
        emit(f"  {k:<18} {v:7.2f} ms  ({100.0 * v / tot:5.1f}%)")
    emit("\nTop 20 CUDA kernels:")
    for r in data.get("top25", [])[:20]:
        emit(f"  {r['ms']:7.2f} ms ({100.0 * r['ms'] / tot:5.1f}%)  x{r['calls']:<4}  {r['name'][:88]}")
    return data


def main():
    t_start = time.time()
    if not Path(DATA_DIR, "train_ids.bin").is_file():
        raise SystemExit(f"Missing {DATA_DIR}/train_ids.bin — run from ~/Lyra")
    emit(f"LYRA FULL EXPOSURE BENCHMARK — started {time.strftime('%Y-%m-%d %H:%M:%S')}")
    emit(f"Dataset: {DATA_DIR} ({TOTAL_TRAIN_TOKENS:,} train tokens)")

    env, sustained_tf = run_env_and_gemm()

    emit("\n" + "=" * 92)
    emit("PHASE 2: FULL TRAIN.PY MATRIX (fwd+loss+bwd+clip+opt, real data, excludes eval/save)")
    emit("=" * 92)
    results = []
    for case in CASES:
        results.append(run_case(case, sustained_tf))

    profiles = {}
    for lbl, preset, fuse, loss_bk in (
        ("350m_unfused_cce", "350m", False, "cce"),
        ("350m_unfused_chunked", "350m", False, "chunked"),
        ("350m_fusemlp_chunked", "350m", True, "chunked"),
    ):
        profiles[lbl] = run_kernel_profile(lbl, preset, fuse, loss_bk)

    emit("\n" + "=" * 92)
    emit("PHASE 4: RANKED LEADERBOARD (ALL PASSING RUNS)")
    emit("=" * 92)
    ok_rows = sorted([r for r in results if r["status"] == "ok"], key=lambda r: r["tok_s"], reverse=True)
    emit(f"{'Case':<31} {'Ctx':>5} {'tok/s':>8} {'s/step':>7} {'TF(a)':>6} {'MFU%':>5} {'vSust%':>6} {'VRAM':>10} {'opt_ms':>7} {'7.16B':>6}")
    emit("-" * 98)
    for r in ok_rows:
        opt_ms = r.get("stages_ms", {}).get("optimizer", 0.0)
        emit(
            f"{r['name']:<31} {r['block_size']:>5} {r['tok_s']:>8,} {r['s_per_step']:>7.3f} "
            f"{r['tflops_incl_attn']:>6.1f} {r['mfu_raw_93_8_pct']:>5.1f} {r['eff_vs_sustained_pct']:>6.1f} "
            f"{r['peak_alloc_gb']:>4.2f}/{r['peak_resv_gb']:<4.2f} {opt_ms:>7.1f} {r['eta_7_16b_hours']:>5.1f}h"
        )
    bad_rows = [r for r in results if r["status"] != "ok"]
    if bad_rows:
        emit("\nFailed / OOM cases:")
        for r in bad_rows:
            emit(f"  {r['name']:<31} {r['status']}")

    total_min = (time.time() - t_start) / 60.0
    emit(f"\nCompleted in {total_min:.1f} min. Saved -> {OUT_TXT} and {OUT_JSON}")

    OUT_TXT.write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    OUT_JSON.write_text(json.dumps({
        "env": env,
        "sustained_gemm_tflops": sustained_tf,
        "cases": results,
        "profiles": profiles,
        "total_minutes": round(total_min, 2),
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

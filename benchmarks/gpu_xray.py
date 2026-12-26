#!/usr/bin/env python3
"""In-depth GPU X-Ray (~90s) for RTX 4060 Ti / Lyra.

Samples nvidia-smi at ~100 ms resolution (steady-state ONLY, zero compile/warmup
contamination!) across 4 isolated workloads:
  A) Pure BF16 GEMM burn (4096x1024x3328)  -> true compute Watt/MHz/TF ceiling
  B) Pure GDDR6 STREAM copy                -> true memory GB/s & Watt ceiling
  C) 350m b8x512 fwd+bwd (triton-all)      -> steady-state training Watts/MHz/util
  D) 350m b8x16 full step (clip+adafactor) -> exact ms + Watt split incl. opt/step gap

Also records clocks_event_reasons (power cap, thermal, idle, brake), PCIe link,
mem clock, util.gpu, util.mem, and percentiles (p10/p50/p90/max) + ASCII sparkline.
Saves full output to gpu_xray_report.txt.
"""

from __future__ import annotations

import os
import statistics
import subprocess
import sys
import threading
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "0")

REPORT = Path("benchmark-results/frontier-4060ti/gpu_xray_report.txt")
LINES = []


def emit(msg: str = "") -> None:
    print(msg, flush=True)
    LINES.append(msg)


def _smi_query_fields():
    base = [
        "power.draw",
        "power.limit",
        "clocks.sm",
        "clocks.max.sm",
        "clocks.mem",
        "clocks.max.mem",
        "temperature.gpu",
        "utilization.gpu",
        "utilization.memory",
        "memory.used",
        "memory.total",
    ]
    # Test newer clocks_event_reasons.active vs older clocks_throttle_reasons.active
    for reason_field in ("clocks_event_reasons.active", "clocks_throttle_reasons.active"):
        try:
            out = subprocess.check_output(
                ["nvidia-smi", f"--query-gpu={reason_field}", "--format=csv,noheader"],
                text=True, stderr=subprocess.DEVNULL, timeout=3,
            ).strip()
            if out:
                return base + [reason_field], reason_field
        except Exception:
            pass
    return base, None


FIELDS, REASON_FIELD = _smi_query_fields()


def _parse_float(v: str) -> float:
    s = v.strip().replace(" W", "").replace(" MHz", "").replace(" MiB", "").replace(" %", "").strip()
    try:
        return float(s)
    except Exception:
        return float("nan")


def decode_reasons(hex_str: str) -> list[str]:
    s = hex_str.strip().lower()
    try:
        bits = int(s, 16) if s.startswith("0x") else int(s)
    except Exception:
        return [hex_str.strip()]
    if bits == 0:
        return ["none"]
    names = {
        0x0001: "gpu_idle",
        0x0002: "app_clock",
        0x0004: "sw_power_cap",
        0x0008: "hw_slowdown",
        0x0010: "sync_boost",
        0x0020: "sw_thermal",
        0x0040: "hw_thermal",
        0x0080: "hw_power_brake",
        0x0100: "display_clock",
    }
    hit = [label for mask, label in names.items() if bits & mask]
    return hit or [hex(bits)]


class FastSampler:
    def __init__(self, interval_s: float = 0.1):
        self.interval = interval_s
        self.samples = []
        self._stop = threading.Event()
        self._t = None
        self._t0 = 0.0

    def _run(self):
        q = ",".join(FIELDS)
        while not self._stop.is_set():
            t = time.perf_counter() - self._t0
            try:
                line = subprocess.check_output(
                    ["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"],
                    text=True, stderr=subprocess.DEVNULL, timeout=2,
                ).strip().splitlines()[0]
                parts = [p.strip() for p in line.split(",")]
                rec = {"t": t}
                for k, v in zip(FIELDS, parts):
                    rec[k] = v if k == REASON_FIELD else _parse_float(v)
                self.samples.append(rec)
            except Exception:
                pass
            self._stop.wait(self.interval)

    def __enter__(self):
        self.samples.clear()
        self._stop.clear()
        self._t0 = time.perf_counter()
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()
        return self

    def __exit__(self, *args):
        self._stop.set()
        if self._t:
            self._t.join(timeout=3)


def _pct(vals: list[float], p: float) -> float:
    if not vals:
        return float("nan")
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return s[idx]


def sparkline(vals: list[float], lo: float, hi: float, width: int = 44) -> str:
    blocks = " ▁▂▃▄▅▆▇█"
    if not vals:
        return ""
    step = max(1, len(vals) / width)
    out = []
    for i in range(width):
        a = int(i * step)
        b = max(a + 1, int((i + 1) * step))
        chunk = vals[a:b]
        if not chunk:
            break
        m = sum(chunk) / len(chunk)
        norm = max(0.0, min(1.0, (m - lo) / max(1e-6, hi - lo)))
        out.append(blocks[int(round(norm * (len(blocks) - 1)))])
    return "".join(out)


def summarize(title: str, samples: list[dict], extra: str = ""):
    emit(f"\n--- {title} ({len(samples)} samples @ ~100ms) ---")
    if extra:
        emit(f"  Throughput: {extra}")
    if not samples:
        emit("  (no samples)")
        return
    def col(k):
        return [r[k] for r in samples if isinstance(r.get(k), float) and r[k] == r[k]]

    pwr = col("power.draw")
    lim = col("power.limit")
    sm = col("clocks.sm")
    memc = col("clocks.mem")
    tmp = col("temperature.gpu")
    ugpu = col("utilization.gpu")
    umem = col("utilization.memory")
    vram = col("memory.used")

    lim_v = lim[-1] if lim else 160.0
    emit(f"  Power (W) : avg={statistics.mean(pwr):5.1f}  p10={_pct(pwr,10):5.1f}  p50={_pct(pwr,50):5.1f}  p90={_pct(pwr,90):5.1f}  max={max(pwr):5.1f}  (cap={lim_v:.0f}W, avg={100*statistics.mean(pwr)/lim_v:.0f}%)")
    emit(f"  Power wave: [{sparkline(pwr, 20, lim_v)}] (20W -> {lim_v:.0f}W)")
    emit(f"  SM (MHz)  : avg={statistics.mean(sm):5.0f}  p10={_pct(sm,10):5.0f}  p50={_pct(sm,50):5.0f}  p90={_pct(sm,90):5.0f}  max={max(sm):5.0f}")
    emit(f"  SM wave   : [{sparkline(sm, 1500, 2900)}] (1500 -> 2900 MHz)")
    emit(f"  Mem (MHz) : avg={statistics.mean(memc):5.0f}  min={min(memc):5.0f}  max={max(memc):5.0f}")
    emit(f"  Util GPU% : avg={statistics.mean(ugpu):5.1f}  p10={_pct(ugpu,10):5.1f}  p50={_pct(ugpu,50):5.1f}  p90={_pct(ugpu,90):5.1f}  max={max(ugpu):5.1f}")
    emit(f"  Util MEM% : avg={statistics.mean(umem):5.1f}  p10={_pct(umem,10):5.1f}  p50={_pct(umem,50):5.1f}  p90={_pct(umem,90):5.1f}  max={max(umem):5.1f}")
    emit(f"  Temp (C)  : start={tmp[0]:4.1f}  end={tmp[-1]:4.1f}  max={max(tmp):4.1f}   VRAM max={max(vram):.0f} MiB")

    if REASON_FIELD:
        cnt = Counter()
        for r in samples:
            for lbl in decode_reasons(str(r.get(REASON_FIELD, "0x0"))):
                cnt[lbl] += 1
        total = len(samples)
        parts = [f"{k}={v}/{total} ({100*v/total:.0f}%)" for k, v in cnt.most_common()]
        emit(f"  Throttle  : {', '.join(parts)}")

    # Print first/last 500ms power to spot ramp vs steady drop
    if len(pwr) >= 12:
        early = statistics.mean(pwr[:5])
        mid = statistics.mean(pwr[len(pwr)//2-2:len(pwr)//2+3])
        late = statistics.mean(pwr[-5:])
        emit(f"  Power drift: first 0.5s={early:.1f}W -> mid={mid:.1f}W -> last 0.5s={late:.1f}W")


def print_static_info():
    emit("=" * 88)
    emit("STATIC GPU & POWER / PCIE LIMITS")
    emit("=" * 88)
    q = "name,driver_version,pstate,persistence_mode,power.limit,power.default_limit,power.min_limit,power.max_limit,clocks.max.sm,clocks.max.mem,pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max,memory.used,memory.total,temperature.gpu"
    try:
        out = subprocess.check_output(["nvidia-smi", f"--query-gpu={q}", "--format=csv"], text=True).strip()
        emit(out)
    except Exception as e:
        emit(f"nvidia-smi static query failed: {e}")


def main():
    import torch
    t_all = time.time()
    print_static_info()
    emit(f"\nPyTorch {torch.__version__}  CUDA={torch.cuda.get_device_name(0)}  reason_field={REASON_FIELD}")
    torch.backends.cuda.matmul.allow_tf32 = True

    # ---- TEST A: Pure GEMM burn (12s steady-state) ----
    a = torch.randn(4096, 1024, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(1024, 3328, device="cuda", dtype=torch.bfloat16)
    for _ in range(100):
        _ = a @ b
    torch.cuda.synchronize()
    flops_per = 2 * 4096 * 1024 * 3328
    with FastSampler(0.1) as fs:
        t0 = time.perf_counter()
        n = 0
        seg_t, seg_n = t0, 0
        segs = []
        while time.perf_counter() - t0 < 12.0:
            _ = a @ b
            n += 1
            seg_n += 1
            if n % 2000 == 0:
                torch.cuda.synchronize()
                now = time.perf_counter()
                segs.append((flops_per * seg_n) / (now - seg_t) / 1e12)
                seg_t, seg_n = now, 0
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
    tf = (flops_per * n) / dt / 1e12
    seg_str = " -> ".join(f"{x:.1f}" for x in segs[:6])
    summarize("TEST A: Pure BF16 GEMM burn (4096x1024x3328, 12s)", fs.samples,
              f"{tf:.1f} TFLOPS avg over {n:,} iters  (chunks: {seg_str} TF)")
    del a, b
    torch.cuda.empty_cache()

    # ---- TEST B: Pure GDDR6 STREAM copy (8s steady-state) ----
    src = torch.empty(128 * 1024 * 1024, device="cuda", dtype=torch.bfloat16)  # 256 MB
    dst = torch.empty_like(src)
    for _ in range(10):
        dst.copy_(src)
    torch.cuda.synchronize()
    bytes_per = src.numel() * 2 * 2  # read + write
    with FastSampler(0.1) as fs:
        t0 = time.perf_counter()
        n = 0
        while time.perf_counter() - t0 < 8.0:
            dst.copy_(src)
            n += 1
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
    gbs = (bytes_per * n) / dt / 1e9
    summarize("TEST B: Pure GDDR6 STREAM copy (256 MB, 8s)", fs.samples,
              f"{gbs:.1f} GB/s achieved ({100*gbs/288.0:.1f}% of 288 GB/s raw peak)")
    del src, dst
    torch.cuda.empty_cache()

    # ---- TEST C: Steady-state 350m b8x512 fwd+bwd (triton-all, compiled, NO warmup in samples!) ----
    from model import GPT, GPTConfig, PRESETS
    cfg = GPTConfig(**PRESETS["350m"], vocab_size=16384, block_size=512,
                    loss_backend="fused-ce", fused_kernels="triton-all")
    m = GPT(cfg).to("cuda", dtype=torch.bfloat16)
    m.configure_gqa(torch.device("cuda"), torch.bfloat16)
    mc = torch.compile(m)
    x = torch.randint(0, 16384, (8, 512), device="cuda")
    y = torch.randint(0, 16384, (8, 512), device="cuda")
    emit("\n  [warming up 350m torch.compile + triton-all outside sampler...]")
    for _ in range(8):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, loss = mc(x, y)
        loss.backward()
        m.zero_grad(set_to_none=True)
    torch.cuda.synchronize()

    with FastSampler(0.1) as fs:
        t0 = time.perf_counter()
        n = 0
        while time.perf_counter() - t0 < 15.0:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, loss = mc(x, y)
            loss.backward()
            m.zero_grad(set_to_none=True)
            n += 1
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
    tps_c = (n * 4096) / dt
    summarize("TEST C: 350m b8x512 fwd+bwd steady-state (triton-all, 15s)", fs.samples,
              f"{tps_c:,.0f} tok/s  ({dt/n*1e3:.1f} ms/microbatch, {n} iters)")

    # ---- TEST D: Full step with DeviceAdafactor SR + grad clip (b8x16, 4 steady steps) ----
    from optim import DeviceAdafactor
    opt = DeviceAdafactor(m.parameters(), lr=3e-4, weight_decay=0.1, fused_sr=True)
    # 1 warmup step
    for _ in range(16):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, loss = mc(x, y)
        (loss / 16.0).backward()
    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
    opt.step()
    m.zero_grad(set_to_none=True)
    torch.cuda.synchronize()

    fwd_bwd_ms, clip_ms, opt_ms = [], [], []
    with FastSampler(0.1) as fs:
        t_loop = time.perf_counter()
        for _ in range(4):
            t0 = time.perf_counter()
            for _ in range(16):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    _, loss = mc(x, y)
                (loss / 16.0).backward()
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            torch.cuda.synchronize()
            t2 = time.perf_counter()
            opt.step()
            m.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            t3 = time.perf_counter()
            fwd_bwd_ms.append((t1 - t0) * 1e3)
            clip_ms.append((t2 - t1) * 1e3)
            opt_ms.append((t3 - t2) * 1e3)
        dt_d = time.perf_counter() - t_loop
    tps_d = (4 * 8 * 512 * 16) / dt_d
    extra_d = (f"{tps_d:,.0f} tok/s  ({dt_d/4:.3f} s/step: "
               f"fwd+bwd={statistics.mean(fwd_bwd_ms):.0f}ms, "
               f"clip={statistics.mean(clip_ms):.1f}ms, "
               f"opt={statistics.mean(opt_ms):.1f}ms)")
    summarize("TEST D: 350m b8x16 full step incl. clip + adafactor-sr (4 steps)", fs.samples, extra_d)

    emit("\n" + "=" * 88)
    emit(f"DIAGNOSIS SUMMARY (total elapsed {time.time() - t_all:.0f}s)")
    emit("=" * 88)
    emit("  Compare TEST A (pure GEMM watts) vs TEST B (pure memory watts) vs TEST C/D (training watts):")
    emit("  - If TEST A hits ~150-160W and TEST B hits ~80-100W, then ANY drop in TEST C/D below 160W")
    emit("    is purely the time fraction spent in memory-bound ops (RMSNorm/SwiGLU/RoPE/Attn)!")
    emit("  - If TEST C/D shows sw_power_cap > 0%, you ARE actually pinned at the 160W power wall!")
    emit("  - If TEST C/D shows gpu_idle > 0%, there IS CPU launch / sync slack we can kill!")
    emit("  - If TEST A itself only hits ~90-120W, something external (power limit / cable / driver)")
    emit("    or unlock state is capping the card!")

    REPORT.write_text("\n".join(LINES) + "\n")
    emit(f"\nSaved to {REPORT}")


if __name__ == "__main__":
    main()

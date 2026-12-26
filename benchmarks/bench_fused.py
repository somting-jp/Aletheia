#!/usr/bin/env python3
"""Fast 4-5 min parity + unlock check + v2 A/B benchmark for Lyra fused Triton kernels.

Tests:
  0) Quick unlocked BF16 GEMM ceiling check + nvidia-smi clock/power
  1) Exact FP32-ref forward & backward parity for atomic-FP32 RMSNorm, Add+RMSNorm,
     1-launch combined Q+K Norm+RoPE (non-contiguous qkv view), and vectorized SwiGLU
  2) Microbatch CUDA kernel profile (350m b8x512 fused-ce): off vs triton vs triton-all
     with FULL untruncated kernel names for top-12 so nothing hides!
  3) Real train.py --bench-current A/B on 350m (fused-ce) and 287m (chunked)
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

PY_BIN = sys.executable
DATA_DIR = "data/pretrain-smollm"
REPORT_TXT = Path("benchmark-results/frontier-4060ti/bench_fused_v2_report.txt")
LINES = []


def emit(msg: str = "") -> None:
    print(msg, flush=True)
    LINES.append(msg)


def check_unlock():
    emit("=" * 88)
    emit("PHASE 0: UNLOCK / GEMM CEILING CHECK")
    emit("=" * 88)
    import torch
    for (m, k, n) in ((4096, 1024, 3328), (4096, 4096, 4096)):
        a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(k, n, device="cuda", dtype=torch.bfloat16)
        for _ in range(10):
            _ = a @ b
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        iters = 60
        for _ in range(iters):
            _ = a @ b
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) / iters
        tf = (2 * m * k * n) / dt / 1e12
        emit(f"  GEMM {m}x{k}x{n} bf16: {tf:5.1f} TFLOPS ({dt*1e3:.3f} ms)")
    try:
        smi = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=power.draw,power.limit,clocks.sm,temperature.gpu,persistence_mode",
             "--format=csv,noheader"], text=True
        ).strip()
        emit(f"  nvidia-smi: {smi}")
    except Exception:
        pass


def check_parity() -> bool:
    emit("\n" + "=" * 88)
    emit("PHASE 1: NUMERICAL PARITY CHECK (V2 ATOMIC-FP32 + 1-LAUNCH QK-NORM+ROPE + SWIGLU)")
    emit("=" * 88)
    import torch
    import torch.nn.functional as F
    from fused_kernels import (
        _HAS_TRITON, _HAS_CUSTOM_OP, _HAS_LIGER,
        fused_rms_norm, fused_add_rms_norm, fused_qk_norm_rope,
        fused_swiglu, fused_swiglu_w12,
    )
    if not torch.cuda.is_available() or not _HAS_TRITON:
        emit(f"SKIP: cuda={torch.cuda.is_available()} triton={_HAS_TRITON}")
        return False
    emit(f"CUDA={torch.cuda.get_device_name(0)}  triton=OK  custom_op={_HAS_CUSTOM_OP}  liger={_HAS_LIGER}")

    torch.manual_seed(0)
    ok = True

    def report(name: str, a: torch.Tensor, b: torch.Tensor, tol: float, is_bf16: bool = False):
        nonlocal ok
        diff = (a.float() - b.float()).abs()
        max_abs = diff.max().item()
        if is_bf16:
            err = (diff / (b.float().abs().clamp_min(1.0))).max().item()
            metric = f"max_rel={err:.3e} (abs={max_abs:.2e})"
        else:
            err = max_abs
            metric = f"max_abs={max_abs:.3e}"
        tag = "PASS" if err <= tol else "FAIL"
        if err > tol:
            ok = False
        emit(f"  [{tag}] {name:<36} {metric}  (tol={tol:.1e})")

    # 1. RMSNorm (atomic FP32 dw)
    for dt, tol_f, tol_g in ((torch.float32, 1e-5, 5e-4), (torch.bfloat16, 2e-2, 3e-2)):
        x = torch.randn(8, 512, 1024, device="cuda", dtype=dt, requires_grad=True)
        w = torch.randn(1024, device="cuda", dtype=dt, requires_grad=True)
        dy = torch.randn_like(x)
        xr, wr = x.detach().float().requires_grad_(True), w.detach().float().requires_grad_(True)
        yr = (xr * xr.pow(2).mean(-1, keepdim=True).add(1e-5).rsqrt()) * wr
        yr.backward(dy.float())
        yt = fused_rms_norm(x, w, 1e-5, backend="triton")
        yt.backward(dy)
        lbl = str(dt).replace("torch.", "")
        report(f"RMSNorm fwd ({lbl})", yt, yr, tol_f, dt == torch.bfloat16)
        report(f"RMSNorm dx  ({lbl})", x.grad, xr.grad, tol_g, dt == torch.bfloat16)
        report(f"RMSNorm dw  ({lbl})", w.grad, wr.grad, tol_g, dt == torch.bfloat16)

    # 2. Add + RMSNorm (atomic FP32 dw)
    scale = 1.0 / (26 ** 0.5)
    for dt, tol_f, tol_g in ((torch.float32, 1e-5, 5e-4), (torch.bfloat16, 2e-2, 3e-2)):
        res = torch.randn(8, 512, 1024, device="cuda", dtype=dt, requires_grad=True)
        dlt = torch.randn(8, 512, 1024, device="cuda", dtype=dt, requires_grad=True)
        w = torch.randn(1024, device="cuda", dtype=dt, requires_grad=True)
        dup = torch.randn_like(res)
        dy = torch.randn_like(res)
        rr = res.detach().float().requires_grad_(True)
        dr = dlt.detach().float().requires_grad_(True)
        wr = w.detach().float().requires_grad_(True)
        xor = rr + dr * scale
        xob = xor.to(dt).float() if dt == torch.bfloat16 else xor
        yr = (xob * xob.pow(2).mean(-1, keepdim=True).add(1e-5).rsqrt()) * wr
        torch.autograd.backward((xor, yr), (dup.float(), dy.float()))
        xot, yt = fused_add_rms_norm(res, dlt, w, scale, 1e-5, backend="triton")
        torch.autograd.backward((xot, yt), (dup, dy))
        lbl = str(dt).replace("torch.", "")
        report(f"Add+RMSNorm x_out ({lbl})", xot, xor, tol_f, dt == torch.bfloat16)
        report(f"Add+RMSNorm y     ({lbl})", yt, yr, tol_f, dt == torch.bfloat16)
        report(f"Add+RMSNorm dres  ({lbl})", res.grad, rr.grad, tol_g, dt == torch.bfloat16)
        report(f"Add+RMSNorm ddlt  ({lbl})", dlt.grad, dr.grad, tol_g, dt == torch.bfloat16)
        report(f"Add+RMSNorm dw    ({lbl})", w.grad, wr.grad, tol_g, dt == torch.bfloat16)

    # 3. Combined 1-launch Q+K Norm+RoPE on non-contiguous qkv.split view
    B, T, Hq, Hkv, hd = 4, 256, 16, 4, 64
    for dt, tol_f, tol_g in ((torch.float32, 1e-5, 5e-4), (torch.bfloat16, 2e-2, 3e-2)):
        qkv = torch.randn(B, T, (Hq + 2 * Hkv) * hd, device="cuda", dtype=dt, requires_grad=True)
        qw = torch.randn(hd, device="cuda", dtype=dt, requires_grad=True)
        kw = torch.randn(hd, device="cuda", dtype=dt, requires_grad=True)
        pos = torch.arange(T, device="cuda", dtype=torch.float32)
        inv = 1.0 / (500000.0 ** (torch.arange(0, hd, 2, device="cuda", dtype=torch.float32) / hd))
        ang = torch.outer(pos, inv)
        cos = ang.cos().contiguous()
        sin = ang.sin().contiguous()
        dqo = torch.randn(B, Hq, T, hd, device="cuda", dtype=dt)
        dko = torch.randn(B, Hkv, T, hd, device="cuda", dtype=dt)

        qkv_r = qkv.detach().float().requires_grad_(True)
        qw_r = qw.detach().float().requires_grad_(True)
        kw_r = kw.detach().float().requires_grad_(True)
        qr, kr, _ = qkv_r.split((Hq * hd, Hkv * hd, Hkv * hd), dim=-1)
        c4, s4 = cos[None, None, :, :], sin[None, None, :, :]
        def _ref(x, H, w):
            x = x.view(B, T, H, hd).transpose(1, 2)
            x = (x * x.pow(2).mean(-1, keepdim=True).add(1e-5).rsqrt()) * w
            x1, x2 = x[..., :hd // 2], x[..., hd // 2:]
            return torch.cat((x1 * c4 - x2 * s4, x2 * c4 + x1 * s4), dim=-1)
        qor, kor = _ref(qr, Hq, qw_r), _ref(kr, Hkv, kw_r)
        torch.autograd.backward((qor, kor), (dqo.float(), dko.float()))

        qt, kt, _ = qkv.split((Hq * hd, Hkv * hd, Hkv * hd), dim=-1)
        qot, kot = fused_qk_norm_rope(
            qt.view(B, T, Hq, hd), kt.view(B, T, Hkv, hd), qw, kw, cos, sin, 1e-5
        )
        torch.autograd.backward((qot, kot), (dqo, dko))
        lbl = str(dt).replace("torch.", "")
        report(f"QK-Norm+RoPE Q fwd ({lbl})", qot, qor, tol_f, dt == torch.bfloat16)
        report(f"QK-Norm+RoPE K fwd ({lbl})", kot, kor, tol_f, dt == torch.bfloat16)
        report(f"QK-Norm+RoPE dqkv  ({lbl})", qkv.grad, qkv_r.grad, tol_g, dt == torch.bfloat16)
        report(f"QK-Norm+RoPE dqw   ({lbl})", qw.grad, qw_r.grad, tol_g, dt == torch.bfloat16)
        report(f"QK-Norm+RoPE dkw   ({lbl})", kw.grad, kw_r.grad, tol_g, dt == torch.bfloat16)

    # 4. Vectorized SwiGLU (4096x8)
    for dt, tol_f, tol_g in ((torch.float32, 1e-5, 5e-4), (torch.bfloat16, 2e-2, 3e-2)):
        g = torch.randn(4, 512, 3328, device="cuda", dtype=dt, requires_grad=True)
        u = torch.randn(4, 512, 3328, device="cuda", dtype=dt, requires_grad=True)
        do = torch.randn_like(g)
        gr, ur = g.detach().float().requires_grad_(True), u.detach().float().requires_grad_(True)
        yr = F.silu(gr) * ur
        yr.backward(do.float())
        yt = fused_swiglu(g, u, backend="triton-all")
        yt.backward(do)
        lbl = str(dt).replace("torch.", "")
        report(f"SwiGLU(4096x8) fwd ({lbl})", yt, yr, tol_f, dt == torch.bfloat16)
        report(f"SwiGLU(4096x8) dg  ({lbl})", g.grad, gr.grad, tol_g, dt == torch.bfloat16)
        report(f"SwiGLU(4096x8) du  ({lbl})", u.grad, ur.grad, tol_g, dt == torch.bfloat16)

    return ok


def profile_one(label: str, fk: str, loss_backend: str = "fused-ce", preset: str = "350m"):
    emit(f"\n--- Profile [{label}] preset={preset} b8x512 loss={loss_backend} fused_kernels={fk} ---")
    code = f"""
import json, torch
from model import GPT, GPTConfig, PRESETS
torch.backends.cuda.matmul.allow_tf32 = True
cfg = GPTConfig(**PRESETS["{preset}"], vocab_size=16384, block_size=512,
                loss_backend="{loss_backend}", fused_kernels="{fk}")
m = GPT(cfg).to("cuda", dtype=torch.bfloat16)
m.configure_gqa(torch.device("cuda"), torch.bfloat16)
mc = torch.compile(m)
x = torch.randint(0, 16384, (8, 512), device="cuda")
y = torch.randint(0, 16384, (8, 512), device="cuda")
for _ in range(5):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        _, loss = mc(x, y)
    loss.backward()
    m.zero_grad(set_to_none=True)
torch.cuda.synchronize()
with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
    with torch.autocast("cuda", dtype=torch.bfloat16):
        _, loss = mc(x, y)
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
tot = sum(r["ms"] for r in rows)
cats = {{"GEMM/Matmul": 0.0, "FlashAttn/SDPA": 0.0, "RMSNorm": 0.0, "SwiGLU/MLP": 0.0, "RoPE/QK-Norm": 0.0, "Loss/CE/CCE": 0.0, "Copy/Cast/Layout": 0.0, "Other": 0.0}}
for r in rows:
    n = r["name"].lower()
    if "flash" in n or "fmha" in n or "attention" in n:
        c = "FlashAttn/SDPA"
    elif "norm_rope" in n or "rope" in n:
        c = "RoPE/QK-Norm"
    elif "rms_norm" in n or "rmsnorm" in n:
        c = "RMSNorm"
    elif "silu" in n or "swiglu" in n:
        c = "SwiGLU/MLP"
    elif any(k in n for k in ("gemm", "cutlass", "cublas", "s1688", "s16816")):
        c = "GEMM/Matmul"
    elif any(k in n for k in ("cross_entropy", "cce", "nll", "logsumexp", "softmax", "fused_ce")):
        c = "Loss/CE/CCE"
    elif any(k in n for k in ("copy", "cat", "transpose", "permute", "elementwise", "index", "embedding")):
        c = "Copy/Cast/Layout"
    else:
        c = "Other"
    cats[c] += r["ms"]
print("PROF_JSON:" + json.dumps({{"total_ms": tot, "cats": cats, "top12": rows[:12]}}))
"""
    p = subprocess.run([PY_BIN, "-c", code], capture_output=True, text=True, timeout=300)
    if p.returncode != 0:
        emit(f"  FAILED: {p.stderr[-900:]}")
        return None
    for line in p.stdout.splitlines():
        if line.startswith("PROF_JSON:"):
            d = json.loads(line[len("PROF_JSON:"):])
            tot = max(d["total_ms"], 1e-6)
            emit(f"  Total CUDA time: {tot:.2f} ms/microbatch  (pure fwd+bwd = {4096/(tot/1e3):,.0f} tok/s)")
            for k, v in sorted(d["cats"].items(), key=lambda kv: kv[1], reverse=True):
                emit(f"    {k:<18} {v:7.2f} ms  ({100*v/tot:5.1f}%)")
            emit("  Top 12 kernels (full names):")
            for r in d["top12"]:
                emit(f"    {r['ms']:7.2f} ms ({100*r['ms']/tot:5.1f}%)  x{r['calls']:<4}  {r['name']}")
            return d
    emit("  FAILED: no PROF_JSON emitted")
    return None


def bench_train(label: str, preset: str, loss_backend: str, fk: str):
    cmd = [
        PY_BIN, "train.py", "--preset", preset, "--data-dir", DATA_DIR,
        "--block-size", "512", "--batch-size", "8", "--accum-steps", "16",
        "--weight-dtype", "bf16", "--optimizer", "adafactor-sr", "--checkpoint", "none",
        "--loss-backend", loss_backend, "--fused-kernels", fk, "--compile",
        "--bench-current", "--bench-warmup", "3", "--bench-steps", "10",
    ]
    emit(f"\n--- train.py [{label}] ---")
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=360)
    if p.returncode != 0:
        emit(f"  FAILED: {p.stderr[-900:]}")
        return None
    m = re.search(r"([0-9,]+)\s+tokens/s,\s+([0-9.]+)\s+s/step,\s+peak allocated\s+([0-9.]+)\s+GB,\s+peak reserved\s+([0-9.]+)\s+GB", p.stdout)
    if not m:
        emit(f"  PARSE FAILED:\n{p.stdout[-600:]}")
        return None
    tps = int(m.group(1).replace(",", ""))
    sps = float(m.group(2))
    alloc, resv = float(m.group(3)), float(m.group(4))
    eta_h = 7_164_191_974 / tps / 3600.0
    emit(f"  OK  {tps:,} tok/s | {sps:.3f} s/step | {alloc:.2f}/{resv:.2f} GB | 7.16B = {eta_h:.1f} h")
    return {"label": label, "tok_s": tps, "s_step": sps, "alloc_gb": alloc, "resv_gb": resv, "eta_h": eta_h}


def main():
    t0 = time.time()
    check_unlock()
    if not check_parity():
        emit("\nWARNING: parity check failed! Aborting speed runs.")
        REPORT_TXT.write_text("\n".join(LINES) + "\n")
        raise SystemExit(1)

    backends = ["off", "triton", "triton-all"]
    try:
        import liger_kernel  # noqa: F401
        backends.append("liger")
    except Exception:
        pass

    emit("\n" + "=" * 88)
    emit("PHASE 2: MICROBATCH CUDA KERNEL PROFILE (350m, b8x512, fused-ce)")
    emit("=" * 88)
    for fk in backends:
        profile_one(f"350m_{fk}", fk, "fused-ce", "350m")

    emit("\n" + "=" * 88)
    emit("PHASE 3: FULL TRAIN.PY --BENCH-CURRENT (real data, b8x16 = 65,536 tok/step)")
    emit("=" * 88)
    results = []
    for preset, loss in (("350m", "fused-ce"), ("287m", "chunked")):
        for fk in backends:
            r = bench_train(f"{preset}_{loss}_{fk}", preset, loss, fk)
            if r:
                results.append(r)

    emit("\n" + "=" * 88)
    emit(f"SUMMARY (elapsed {(time.time() - t0)/60:.1f} min)")
    emit("=" * 88)
    for r in results:
        emit(f"  {r['label']:<26} {r['tok_s']:>7,} tok/s | {r['s_step']:.3f}s | {r['alloc_gb']:.2f}/{r['resv_gb']:.2f} GB | 7.16B={r['eta_h']:.1f}h")

    REPORT_TXT.write_text("\n".join(LINES) + "\n")
    emit(f"\nSaved report to {REPORT_TXT}")


if __name__ == "__main__":
    main()

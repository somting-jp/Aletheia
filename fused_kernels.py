"""Fused Triton kernels v2 for Lyra (RTX 4060 Ti / Ada & newer).

Profiler-tuned v2 improvements (directly from bench_fused_report):
  1. Atomic FP32 L2 dweight reductions (tl.atomic_add on 4 KB / 256 B FP32 buffer)
     eliminates ALL 104 partial_dw scratch allocations + 104 sum(dim=0) launches.
  2. Combined Q+K Norm+RoPE (fused_qk_norm_rope): 1 kernel launch per layer (x26
     instead of x52), loads cos/sin ONCE for all Hq + Hkv heads, reads qkv.split
     views directly, and writes contiguous (B, H, T, hd) for FlashAttention
     (measured -26% flash_fwd_kernel time!).
  3. Default backend="triton" lets torch.compile Inductor handle SwiGLU (Inductor
     hit 25.53 ms = ~222 GB/s vs v1 BLOCK=1024 at 27.04 ms).
     backend="triton-all" additionally runs vectorized BLOCK=4096, num_warps=8
     SwiGLU kernels for A/B comparison.

Design guarantees:
  - 100% identical state_dict / checkpoint layout as standard PyTorch modules.
  - Registered via torch.library.custom_op (+ register_fake + register_autograd)
    when available so torch.compile traces with zero graph breaks.
  - Graceful fallback to standard PyTorch on CPU, unsupported dtypes/shapes, or
    when Triton is unavailable.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn.functional as F

_HAS_TRITON = False
try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except Exception:
    triton = None
    tl = None

_HAS_CUSTOM_OP = (
    hasattr(torch, "library")
    and hasattr(torch.library, "custom_op")
    and hasattr(torch.library, "register_autograd")
)

_HAS_LIGER = False
try:
    from liger_kernel.ops.rms_norm import LigerRMSNormFunction as _LigerRMSNormFn
    from liger_kernel.ops.swiglu import LigerSiLUMulFunction as _LigerSiLUMulFn
    _HAS_LIGER = True
except Exception:
    _LigerRMSNormFn = None
    _LigerSiLUMulFn = None


def _num_sms(device: torch.device) -> int:
    try:
        return max(1, torch.cuda.get_device_properties(device).multi_processor_count)
    except Exception:
        return 32


# =============================================================================
# Triton kernel definitions
# =============================================================================
if _HAS_TRITON:

    @triton.jit
    def _rms_norm_fwd_kernel(
        X_ptr,
        W_ptr,
        Y_ptr,
        R_ptr,
        stride_x,
        stride_y,
        N,
        inv_N,
        eps,
        BLOCK_N: tl.constexpr,
    ):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK_N)
        mask = cols < N
        x = tl.load(X_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        mean_sq = tl.sum(x * x, axis=0) * inv_N
        r = tl.rsqrt(mean_sq + eps)
        tl.store(R_ptr + row, r)
        y = (x * r) * w
        tl.store(Y_ptr + row * stride_y + cols, y.to(Y_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _rms_norm_bwd_kernel(
        X_ptr,
        W_ptr,
        DY_ptr,
        R_ptr,
        DX_ptr,
        DW_ptr,   # FP32 (N,), zero-initialized
        stride_x,
        stride_dy,
        stride_dx,
        M,
        N,
        inv_N,
        BLOCK_N: tl.constexpr,
    ):
        pid = tl.program_id(0)
        num_progs = tl.num_programs(0)
        cols = tl.arange(0, BLOCK_N)
        mask = cols < N
        w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        dw_acc = tl.zeros((BLOCK_N,), dtype=tl.float32)

        for row in range(pid, M, num_progs):
            x = tl.load(X_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
            dy = tl.load(DY_ptr + row * stride_dy + cols, mask=mask, other=0.0).to(tl.float32)
            r = tl.load(R_ptr + row).to(tl.float32)
            xhat = x * r
            dw_acc += dy * xhat
            g = dy * w
            c = tl.sum(g * xhat, axis=0) * inv_N
            dx = r * (g - xhat * c)
            tl.store(DX_ptr + row * stride_dx + cols, dx.to(DX_ptr.dtype.element_ty), mask=mask)

        tl.atomic_add(DW_ptr + cols, dw_acc, mask=mask)

    @triton.jit
    def _add_rms_norm_fwd_kernel(
        RES_ptr,
        DELTA_ptr,
        W_ptr,
        XOUT_ptr,
        Y_ptr,
        R_ptr,
        stride_r,
        stride_d,
        stride_xo,
        stride_y,
        scale,
        N,
        inv_N,
        eps,
        BLOCK_N: tl.constexpr,
    ):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK_N)
        mask = cols < N
        res = tl.load(RES_ptr + row * stride_r + cols, mask=mask, other=0.0).to(tl.float32)
        delta = tl.load(DELTA_ptr + row * stride_d + cols, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        x = res + delta * scale
        tl.store(XOUT_ptr + row * stride_xo + cols, x.to(XOUT_ptr.dtype.element_ty), mask=mask)
        mean_sq = tl.sum(x * x, axis=0) * inv_N
        r = tl.rsqrt(mean_sq + eps)
        tl.store(R_ptr + row, r)
        y = (x * r) * w
        tl.store(Y_ptr + row * stride_y + cols, y.to(Y_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _add_rms_norm_bwd_kernel(
        XOUT_ptr,
        W_ptr,
        DXOUT_UP_ptr,
        DY_ptr,
        R_ptr,
        DRES_ptr,
        DDELTA_ptr,
        DW_ptr,   # FP32 (N,), zero-initialized
        stride_xo,
        stride_up,
        stride_dy,
        stride_dr,
        stride_dd,
        scale,
        M,
        N,
        inv_N,
        BLOCK_N: tl.constexpr,
    ):
        pid = tl.program_id(0)
        num_progs = tl.num_programs(0)
        cols = tl.arange(0, BLOCK_N)
        mask = cols < N
        w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        dw_acc = tl.zeros((BLOCK_N,), dtype=tl.float32)

        for row in range(pid, M, num_progs):
            x = tl.load(XOUT_ptr + row * stride_xo + cols, mask=mask, other=0.0).to(tl.float32)
            up = tl.load(DXOUT_UP_ptr + row * stride_up + cols, mask=mask, other=0.0).to(tl.float32)
            dy = tl.load(DY_ptr + row * stride_dy + cols, mask=mask, other=0.0).to(tl.float32)
            r = tl.load(R_ptr + row).to(tl.float32)
            xhat = x * r
            dw_acc += dy * xhat
            g = dy * w
            c = tl.sum(g * xhat, axis=0) * inv_N
            dx_norm = r * (g - xhat * c)
            d_total = up + dx_norm
            tl.store(DRES_ptr + row * stride_dr + cols, d_total.to(DRES_ptr.dtype.element_ty), mask=mask)
            tl.store(
                DDELTA_ptr + row * stride_dd + cols,
                (d_total * scale).to(DDELTA_ptr.dtype.element_ty),
                mask=mask,
            )

        tl.atomic_add(DW_ptr + cols, dw_acc, mask=mask)

    @triton.jit
    def _qk_norm_rope_fwd_kernel(
        Q_ptr,      # (B, T, Hq, hd) view into qkv
        K_ptr,      # (B, T, Hkv, hd) view into qkv
        QW_ptr,     # (hd,)
        KW_ptr,     # (hd,)
        COS_ptr,    # (T, half_hd) fp32
        SIN_ptr,    # (T, half_hd) fp32
        QO_ptr,     # (B, Hq, T, hd) contiguous
        KO_ptr,     # (B, Hkv, T, hd) contiguous
        QR_ptr,     # (B, T, Hq) fp32 contiguous
        KR_ptr,     # (B, T, Hkv) fp32 contiguous
        sq_b, sq_t, sq_h,
        sk_b, sk_t, sk_h,
        sqo_b, sqo_h, sqo_t,
        sko_b, sko_h, sko_t,
        T,
        Hq,
        Hkv,
        half_hd,
        inv_hd,
        eps,
        BLOCK_HALF: tl.constexpr,
    ):
        # One program per (b, t): loads cos, sin, qw, kw ONCE across all Hq + Hkv heads.
        bt = tl.program_id(0)
        b = bt // T
        t = bt - b * T
        offs = tl.arange(0, BLOCK_HALF)
        mask = offs < half_hd

        c = tl.load(COS_ptr + t * half_hd + offs, mask=mask, other=0.0).to(tl.float32)
        s = tl.load(SIN_ptr + t * half_hd + offs, mask=mask, other=0.0).to(tl.float32)

        qw1 = tl.load(QW_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        qw2 = tl.load(QW_ptr + half_hd + offs, mask=mask, other=0.0).to(tl.float32)
        q_base = Q_ptr + b * sq_b + t * sq_t
        qo_base = QO_ptr + b * sqo_b + t * sqo_t
        qr_base = QR_ptr + bt * Hq
        for h in range(Hq):
            x_row = q_base + h * sq_h
            x1 = tl.load(x_row + offs, mask=mask, other=0.0).to(tl.float32)
            x2 = tl.load(x_row + half_hd + offs, mask=mask, other=0.0).to(tl.float32)
            r = tl.rsqrt(tl.sum(x1 * x1 + x2 * x2, axis=0) * inv_hd + eps)
            tl.store(qr_base + h, r)
            z1 = (x1 * r) * qw1
            z2 = (x2 * r) * qw2
            y1 = z1 * c - z2 * s
            y2 = z2 * c + z1 * s
            y_row = qo_base + h * sqo_h
            tl.store(y_row + offs, y1.to(QO_ptr.dtype.element_ty), mask=mask)
            tl.store(y_row + half_hd + offs, y2.to(QO_ptr.dtype.element_ty), mask=mask)

        kw1 = tl.load(KW_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        kw2 = tl.load(KW_ptr + half_hd + offs, mask=mask, other=0.0).to(tl.float32)
        k_base = K_ptr + b * sk_b + t * sk_t
        ko_base = KO_ptr + b * sko_b + t * sko_t
        kr_base = KR_ptr + bt * Hkv
        for h in range(Hkv):
            x_row = k_base + h * sk_h
            x1 = tl.load(x_row + offs, mask=mask, other=0.0).to(tl.float32)
            x2 = tl.load(x_row + half_hd + offs, mask=mask, other=0.0).to(tl.float32)
            r = tl.rsqrt(tl.sum(x1 * x1 + x2 * x2, axis=0) * inv_hd + eps)
            tl.store(kr_base + h, r)
            z1 = (x1 * r) * kw1
            z2 = (x2 * r) * kw2
            y1 = z1 * c - z2 * s
            y2 = z2 * c + z1 * s
            y_row = ko_base + h * sko_h
            tl.store(y_row + offs, y1.to(KO_ptr.dtype.element_ty), mask=mask)
            tl.store(y_row + half_hd + offs, y2.to(KO_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _qk_norm_rope_bwd_kernel(
        Q_ptr,      # (B, T, Hq, hd)
        K_ptr,      # (B, T, Hkv, hd)
        QW_ptr,     # (hd,)
        KW_ptr,     # (hd,)
        COS_ptr,    # (T, half_hd) fp32
        SIN_ptr,    # (T, half_hd) fp32
        DQO_ptr,    # (B, Hq, T, hd) contiguous
        DKO_ptr,    # (B, Hkv, T, hd) contiguous
        QR_ptr,     # (B, T, Hq) fp32
        KR_ptr,     # (B, T, Hkv) fp32
        DQ_ptr,     # (B, T, Hq, hd) contiguous
        DK_ptr,     # (B, T, Hkv, hd) contiguous
        DQW_ptr,    # FP32 (hd,), zero-initialized
        DKW_ptr,    # FP32 (hd,), zero-initialized
        sq_b, sq_t, sq_h,
        sk_b, sk_t, sk_h,
        sdqo_b, sdqo_h, sdqo_t,
        sdko_b, sdko_h, sdko_t,
        sdq_b, sdq_t, sdq_h,
        sdk_b, sdk_t, sdk_h,
        BT,
        T,
        Hq,
        Hkv,
        half_hd,
        inv_hd,
        BLOCK_HALF: tl.constexpr,
    ):
        pid = tl.program_id(0)
        num_progs = tl.num_programs(0)
        offs = tl.arange(0, BLOCK_HALF)
        mask = offs < half_hd

        qw1 = tl.load(QW_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        qw2 = tl.load(QW_ptr + half_hd + offs, mask=mask, other=0.0).to(tl.float32)
        kw1 = tl.load(KW_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        kw2 = tl.load(KW_ptr + half_hd + offs, mask=mask, other=0.0).to(tl.float32)

        dqw1_acc = tl.zeros((BLOCK_HALF,), dtype=tl.float32)
        dqw2_acc = tl.zeros((BLOCK_HALF,), dtype=tl.float32)
        dkw1_acc = tl.zeros((BLOCK_HALF,), dtype=tl.float32)
        dkw2_acc = tl.zeros((BLOCK_HALF,), dtype=tl.float32)

        for bt in range(pid, BT, num_progs):
            b = bt // T
            t = bt - b * T
            c = tl.load(COS_ptr + t * half_hd + offs, mask=mask, other=0.0).to(tl.float32)
            s = tl.load(SIN_ptr + t * half_hd + offs, mask=mask, other=0.0).to(tl.float32)

            q_base = Q_ptr + b * sq_b + t * sq_t
            dqo_base = DQO_ptr + b * sdqo_b + t * sdqo_t
            dq_base = DQ_ptr + b * sdq_b + t * sdq_t
            qr_base = QR_ptr + bt * Hq
            for h in range(Hq):
                x_row = q_base + h * sq_h
                dy_row = dqo_base + h * sdqo_h
                dx_row = dq_base + h * sdq_h
                x1 = tl.load(x_row + offs, mask=mask, other=0.0).to(tl.float32)
                x2 = tl.load(x_row + half_hd + offs, mask=mask, other=0.0).to(tl.float32)
                dy1 = tl.load(dy_row + offs, mask=mask, other=0.0).to(tl.float32)
                dy2 = tl.load(dy_row + half_hd + offs, mask=mask, other=0.0).to(tl.float32)
                r = tl.load(qr_base + h).to(tl.float32)

                dz1 = dy1 * c + dy2 * s
                dz2 = dy2 * c - dy1 * s
                xhat1 = x1 * r
                xhat2 = x2 * r
                dqw1_acc += dz1 * xhat1
                dqw2_acc += dz2 * xhat2
                g1 = dz1 * qw1
                g2 = dz2 * qw2
                dot = tl.sum(g1 * xhat1 + g2 * xhat2, axis=0) * inv_hd
                tl.store(dx_row + offs, (r * (g1 - xhat1 * dot)).to(DQ_ptr.dtype.element_ty), mask=mask)
                tl.store(dx_row + half_hd + offs, (r * (g2 - xhat2 * dot)).to(DQ_ptr.dtype.element_ty), mask=mask)

            k_base = K_ptr + b * sk_b + t * sk_t
            dko_base = DKO_ptr + b * sdko_b + t * sdko_t
            dk_base = DK_ptr + b * sdk_b + t * sdk_t
            kr_base = KR_ptr + bt * Hkv
            for h in range(Hkv):
                x_row = k_base + h * sk_h
                dy_row = dko_base + h * sdko_h
                dx_row = dk_base + h * sdk_h
                x1 = tl.load(x_row + offs, mask=mask, other=0.0).to(tl.float32)
                x2 = tl.load(x_row + half_hd + offs, mask=mask, other=0.0).to(tl.float32)
                dy1 = tl.load(dy_row + offs, mask=mask, other=0.0).to(tl.float32)
                dy2 = tl.load(dy_row + half_hd + offs, mask=mask, other=0.0).to(tl.float32)
                r = tl.load(kr_base + h).to(tl.float32)

                dz1 = dy1 * c + dy2 * s
                dz2 = dy2 * c - dy1 * s
                xhat1 = x1 * r
                xhat2 = x2 * r
                dkw1_acc += dz1 * xhat1
                dkw2_acc += dz2 * xhat2
                g1 = dz1 * kw1
                g2 = dz2 * kw2
                dot = tl.sum(g1 * xhat1 + g2 * xhat2, axis=0) * inv_hd
                tl.store(dx_row + offs, (r * (g1 - xhat1 * dot)).to(DK_ptr.dtype.element_ty), mask=mask)
                tl.store(dx_row + half_hd + offs, (r * (g2 - xhat2 * dot)).to(DK_ptr.dtype.element_ty), mask=mask)

        tl.atomic_add(DQW_ptr + offs, dqw1_acc, mask=mask)
        tl.atomic_add(DQW_ptr + half_hd + offs, dqw2_acc, mask=mask)
        tl.atomic_add(DKW_ptr + offs, dkw1_acc, mask=mask)
        tl.atomic_add(DKW_ptr + half_hd + offs, dkw2_acc, mask=mask)

    @triton.jit
    def _swiglu_fwd_kernel(
        G_ptr,
        U_ptr,
        O_ptr,
        n_elements,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        g = tl.load(G_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        u = tl.load(U_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        sig = tl.sigmoid(g)
        out = (g * sig) * u
        tl.store(O_ptr + offs, out.to(O_ptr.dtype.element_ty), mask=mask, eviction_policy="evict_first")

    @triton.jit
    def _swiglu_bwd_kernel(
        G_ptr,
        U_ptr,
        DO_ptr,
        DG_ptr,
        DU_ptr,
        n_elements,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        g = tl.load(G_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(U_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        do = tl.load(DO_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        sig = tl.sigmoid(g)
        du = do * (g * sig)
        dg = do * u * (sig * (1.0 + g * (1.0 - sig)))
        tl.store(DG_ptr + offs, dg.to(DG_ptr.dtype.element_ty), mask=mask)
        tl.store(DU_ptr + offs, du.to(DU_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _swiglu_fused_w12_fwd_kernel(
        GU_ptr,
        O_ptr,
        M,
        H,
        stride_gu,
        stride_o,
        BLOCK_H: tl.constexpr,
    ):
        row = tl.program_id(0)
        col_blk = tl.program_id(1)
        cols = col_blk * BLOCK_H + tl.arange(0, BLOCK_H)
        mask = cols < H
        gu_row = GU_ptr + row * stride_gu
        g = tl.load(gu_row + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        u = tl.load(gu_row + H + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        out = (g * tl.sigmoid(g)) * u
        tl.store(O_ptr + row * stride_o + cols, out.to(O_ptr.dtype.element_ty), mask=mask, eviction_policy="evict_first")

    @triton.jit
    def _swiglu_fused_w12_bwd_kernel(
        GU_ptr,
        DO_ptr,
        DGU_ptr,
        M,
        H,
        stride_gu,
        stride_do,
        stride_dgu,
        BLOCK_H: tl.constexpr,
    ):
        row = tl.program_id(0)
        col_blk = tl.program_id(1)
        cols = col_blk * BLOCK_H + tl.arange(0, BLOCK_H)
        mask = cols < H
        gu_row = GU_ptr + row * stride_gu
        dgu_row = DGU_ptr + row * stride_dgu
        g = tl.load(gu_row + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        u = tl.load(gu_row + H + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        do = tl.load(DO_ptr + row * stride_do + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        sig = tl.sigmoid(g)
        du = do * (g * sig)
        dg = do * u * (sig * (1.0 + g * (1.0 - sig)))
        tl.store(dgu_row + cols, dg.to(DGU_ptr.dtype.element_ty), mask=mask, eviction_policy="evict_first")
        tl.store(dgu_row + H + cols, du.to(DGU_ptr.dtype.element_ty), mask=mask, eviction_policy="evict_first")


# =============================================================================
# Raw Triton launch helpers
# =============================================================================
def _choose_warps(block_n: int) -> int:
    if block_n <= 256:
        return 2
    if block_n <= 1024:
        return 4
    if block_n <= 4096:
        return 8
    return 16


def _launch_rms_norm_fwd(x: torch.Tensor, w: torch.Tensor, eps: float) -> Tuple[torch.Tensor, torch.Tensor]:
    orig_shape = x.shape
    N = orig_shape[-1]
    x_2d = x.contiguous().view(-1, N)
    M = x_2d.size(0)
    y = torch.empty_like(x_2d)
    r = torch.empty((M,), device=x.device, dtype=torch.float32)
    BLOCK_N = max(64, triton.next_power_of_2(N))
    _rms_norm_fwd_kernel[(M,)](
        x_2d, w.contiguous(), y, r,
        x_2d.stride(0), y.stride(0),
        N, 1.0 / N, float(eps),
        BLOCK_N=BLOCK_N, num_warps=_choose_warps(BLOCK_N),
    )
    return y.view(orig_shape), r


def _launch_rms_norm_bwd(
    x: torch.Tensor, w: torch.Tensor, r: torch.Tensor, dy: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    orig_shape = x.shape
    N = orig_shape[-1]
    x_2d = x.contiguous().view(-1, N)
    dy_2d = dy.contiguous().view(-1, N)
    M = x_2d.size(0)
    dx = torch.empty_like(x_2d)
    dw_fp32 = torch.zeros((N,), device=x.device, dtype=torch.float32)
    num_progs = min(M, max(1, 4 * _num_sms(x.device)))
    BLOCK_N = max(64, triton.next_power_of_2(N))
    _rms_norm_bwd_kernel[(num_progs,)](
        x_2d, w.contiguous(), dy_2d, r, dx, dw_fp32,
        x_2d.stride(0), dy_2d.stride(0), dx.stride(0),
        M, N, 1.0 / N,
        BLOCK_N=BLOCK_N, num_warps=_choose_warps(BLOCK_N),
    )
    dw = dw_fp32 if w.dtype == torch.float32 else dw_fp32.to(w.dtype)
    return dx.view(orig_shape), dw


def _launch_add_rms_norm_fwd(
    res: torch.Tensor, delta: torch.Tensor, w: torch.Tensor, scale: float, eps: float
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    orig_shape = res.shape
    N = orig_shape[-1]
    res_2d = res.contiguous().view(-1, N)
    delta_2d = delta.contiguous().view(-1, N)
    M = res_2d.size(0)
    x_out = torch.empty_like(res_2d)
    y = torch.empty_like(res_2d)
    r = torch.empty((M,), device=res.device, dtype=torch.float32)
    BLOCK_N = max(64, triton.next_power_of_2(N))
    _add_rms_norm_fwd_kernel[(M,)](
        res_2d, delta_2d, w.contiguous(), x_out, y, r,
        res_2d.stride(0), delta_2d.stride(0), x_out.stride(0), y.stride(0),
        float(scale), N, 1.0 / N, float(eps),
        BLOCK_N=BLOCK_N, num_warps=_choose_warps(BLOCK_N),
    )
    return x_out.view(orig_shape), y.view(orig_shape), r


def _launch_add_rms_norm_bwd(
    x_out: torch.Tensor, w: torch.Tensor, r: torch.Tensor,
    dx_up: torch.Tensor, dy: torch.Tensor, scale: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    orig_shape = x_out.shape
    N = orig_shape[-1]
    xo_2d = x_out.contiguous().view(-1, N)
    up_2d = dx_up.contiguous().view(-1, N)
    dy_2d = dy.contiguous().view(-1, N)
    M = xo_2d.size(0)
    dres = torch.empty_like(xo_2d)
    ddelta = torch.empty_like(xo_2d)
    dw_fp32 = torch.zeros((N,), device=x_out.device, dtype=torch.float32)
    num_progs = min(M, max(1, 4 * _num_sms(x_out.device)))
    BLOCK_N = max(64, triton.next_power_of_2(N))
    _add_rms_norm_bwd_kernel[(num_progs,)](
        xo_2d, w.contiguous(), up_2d, dy_2d, r, dres, ddelta, dw_fp32,
        xo_2d.stride(0), up_2d.stride(0), dy_2d.stride(0),
        dres.stride(0), ddelta.stride(0),
        float(scale), M, N, 1.0 / N,
        BLOCK_N=BLOCK_N, num_warps=_choose_warps(BLOCK_N),
    )
    dw = dw_fp32 if w.dtype == torch.float32 else dw_fp32.to(w.dtype)
    return dres.view(orig_shape), ddelta.view(orig_shape), dw


def _launch_qk_norm_rope_fwd(
    q: torch.Tensor, k: torch.Tensor, qw: torch.Tensor, kw: torch.Tensor,
    cos: torch.Tensor, sin: torch.Tensor, eps: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if q.stride(-1) != 1:
        q = q.contiguous()
    if k.stride(-1) != 1:
        k = k.contiguous()
    B, T, Hq, hd = q.shape
    Hkv = k.size(2)
    half_hd = hd // 2
    qo = torch.empty((B, Hq, T, hd), device=q.device, dtype=q.dtype)
    ko = torch.empty((B, Hkv, T, hd), device=k.device, dtype=k.dtype)
    qr = torch.empty((B, T, Hq), device=q.device, dtype=torch.float32)
    kr = torch.empty((B, T, Hkv), device=k.device, dtype=torch.float32)
    BLOCK_HALF = max(16, triton.next_power_of_2(half_hd))
    _qk_norm_rope_fwd_kernel[(B * T,)](
        q, k, qw.contiguous(), kw.contiguous(), cos.contiguous(), sin.contiguous(),
        qo, ko, qr, kr,
        q.stride(0), q.stride(1), q.stride(2),
        k.stride(0), k.stride(1), k.stride(2),
        qo.stride(0), qo.stride(1), qo.stride(2),
        ko.stride(0), ko.stride(1), ko.stride(2),
        T, Hq, Hkv, half_hd, 1.0 / hd, float(eps),
        BLOCK_HALF=BLOCK_HALF, num_warps=1 if BLOCK_HALF <= 64 else 2,
    )
    return qo, ko, qr, kr


def _launch_qk_norm_rope_bwd(
    q: torch.Tensor, k: torch.Tensor, qw: torch.Tensor, kw: torch.Tensor,
    cos: torch.Tensor, sin: torch.Tensor,
    qr: torch.Tensor, kr: torch.Tensor,
    dqo: torch.Tensor, dko: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if q.stride(-1) != 1:
        q = q.contiguous()
    if k.stride(-1) != 1:
        k = k.contiguous()
    if not dqo.is_contiguous():
        dqo = dqo.contiguous()
    if not dko.is_contiguous():
        dko = dko.contiguous()
    B, T, Hq, hd = q.shape
    Hkv = k.size(2)
    BT = B * T
    half_hd = hd // 2
    dq = torch.empty((B, T, Hq, hd), device=q.device, dtype=q.dtype)
    dk = torch.empty((B, T, Hkv, hd), device=k.device, dtype=k.dtype)
    dqw_fp32 = torch.zeros((hd,), device=q.device, dtype=torch.float32)
    dkw_fp32 = torch.zeros((hd,), device=k.device, dtype=torch.float32)
    num_progs = min(BT, max(1, 16 * _num_sms(q.device)))
    BLOCK_HALF = max(16, triton.next_power_of_2(half_hd))
    _qk_norm_rope_bwd_kernel[(num_progs,)](
        q, k, qw.contiguous(), kw.contiguous(), cos.contiguous(), sin.contiguous(),
        dqo, dko, qr, kr, dq, dk, dqw_fp32, dkw_fp32,
        q.stride(0), q.stride(1), q.stride(2),
        k.stride(0), k.stride(1), k.stride(2),
        dqo.stride(0), dqo.stride(1), dqo.stride(2),
        dko.stride(0), dko.stride(1), dko.stride(2),
        dq.stride(0), dq.stride(1), dq.stride(2),
        dk.stride(0), dk.stride(1), dk.stride(2),
        BT, T, Hq, Hkv, half_hd, 1.0 / hd,
        BLOCK_HALF=BLOCK_HALF, num_warps=1 if BLOCK_HALF <= 64 else 2,
    )
    dqw = dqw_fp32 if qw.dtype == torch.float32 else dqw_fp32.to(qw.dtype)
    dkw = dkw_fp32 if kw.dtype == torch.float32 else dkw_fp32.to(kw.dtype)
    return dq, dk, dqw, dkw


def _launch_swiglu_fwd(g: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    g_c = g.contiguous()
    u_c = u.contiguous()
    out = torch.empty_like(g_c)
    n = g_c.numel()
    BLOCK = 4096
    _swiglu_fwd_kernel[(triton.cdiv(n, BLOCK),)](g_c, u_c, out, n, BLOCK=BLOCK, num_warps=8)
    return out


def _launch_swiglu_bwd(
    g: torch.Tensor, u: torch.Tensor, do: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    g_c = g.contiguous()
    u_c = u.contiguous()
    do_c = do.contiguous()
    dg = torch.empty_like(g_c)
    du = torch.empty_like(u_c)
    n = g_c.numel()
    BLOCK = 4096
    _swiglu_bwd_kernel[(triton.cdiv(n, BLOCK),)](g_c, u_c, do_c, dg, du, n, BLOCK=BLOCK, num_warps=4)
    return dg, du


def _launch_swiglu_w12_fwd(gu: torch.Tensor) -> torch.Tensor:
    orig_shape = gu.shape
    H = orig_shape[-1] // 2
    gu_2d = gu.contiguous().view(-1, 2 * H)
    M = gu_2d.size(0)
    out = torch.empty((M, H), device=gu.device, dtype=gu.dtype)
    BLOCK_H = 1024
    grid = (M, triton.cdiv(H, BLOCK_H))
    _swiglu_fused_w12_fwd_kernel[grid](
        gu_2d, out, M, H, gu_2d.stride(0), out.stride(0), BLOCK_H=BLOCK_H, num_warps=8
    )
    return out.view(*orig_shape[:-1], H)


def _launch_swiglu_w12_bwd(gu: torch.Tensor, do: torch.Tensor) -> torch.Tensor:
    orig_shape = gu.shape
    H = orig_shape[-1] // 2
    gu_2d = gu.contiguous().view(-1, 2 * H)
    do_2d = do.contiguous().view(-1, H)
    M = gu_2d.size(0)
    dgu = torch.empty_like(gu_2d)
    BLOCK_H = 1024
    grid = (M, triton.cdiv(H, BLOCK_H))
    _swiglu_fused_w12_bwd_kernel[grid](
        gu_2d, do_2d, dgu, M, H, gu_2d.stride(0), do_2d.stride(0), dgu.stride(0),
        BLOCK_H=BLOCK_H, num_warps=8,
    )
    return dgu.view(orig_shape)


# =============================================================================
# torch.library custom_op registration (zero graph breaks under torch.compile)
# =============================================================================
if _HAS_TRITON and _HAS_CUSTOM_OP:

    @torch.library.custom_op("lyra::rms_norm_fwd", mutates_args=())
    def _op_rms_norm_fwd(x: torch.Tensor, w: torch.Tensor, eps: float) -> Tuple[torch.Tensor, torch.Tensor]:
        return _launch_rms_norm_fwd(x, w, eps)

    @_op_rms_norm_fwd.register_fake
    def _(x: torch.Tensor, w: torch.Tensor, eps: float) -> Tuple[torch.Tensor, torch.Tensor]:
        M = x.numel() // x.size(-1)
        return torch.empty_like(x), x.new_empty((M,), dtype=torch.float32)

    @torch.library.custom_op("lyra::rms_norm_bwd", mutates_args=())
    def _op_rms_norm_bwd(
        x: torch.Tensor, w: torch.Tensor, r: torch.Tensor, dy: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return _launch_rms_norm_bwd(x, w, r, dy)

    @_op_rms_norm_bwd.register_fake
    def _(
        x: torch.Tensor, w: torch.Tensor, r: torch.Tensor, dy: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return torch.empty_like(x), torch.empty_like(w)

    def _rms_norm_setup(ctx, inputs, output):
        x, w, _eps = inputs
        _y, r = output
        ctx.save_for_backward(x, w, r)

    def _rms_norm_backward(ctx, dy, _dr):
        x, w, r = ctx.saved_tensors
        dx, dw = torch.ops.lyra.rms_norm_bwd(x, w, r, dy)
        return dx, dw, None

    torch.library.register_autograd(
        "lyra::rms_norm_fwd", _rms_norm_backward, setup_context=_rms_norm_setup
    )

    # --- Add + RMSNorm ---
    @torch.library.custom_op("lyra::add_rms_norm_fwd", mutates_args=())
    def _op_add_rms_norm_fwd(
        res: torch.Tensor, delta: torch.Tensor, w: torch.Tensor, scale: float, eps: float
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return _launch_add_rms_norm_fwd(res, delta, w, scale, eps)

    @_op_add_rms_norm_fwd.register_fake
    def _(
        res: torch.Tensor, delta: torch.Tensor, w: torch.Tensor, scale: float, eps: float
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        M = res.numel() // res.size(-1)
        return torch.empty_like(res), torch.empty_like(res), res.new_empty((M,), dtype=torch.float32)

    @torch.library.custom_op("lyra::add_rms_norm_bwd", mutates_args=())
    def _op_add_rms_norm_bwd(
        x_out: torch.Tensor, w: torch.Tensor, r: torch.Tensor,
        dx_up: torch.Tensor, dy: torch.Tensor, scale: float,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return _launch_add_rms_norm_bwd(x_out, w, r, dx_up, dy, scale)

    @_op_add_rms_norm_bwd.register_fake
    def _(
        x_out: torch.Tensor, w: torch.Tensor, r: torch.Tensor,
        dx_up: torch.Tensor, dy: torch.Tensor, scale: float,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return torch.empty_like(x_out), torch.empty_like(x_out), torch.empty_like(w)

    def _add_rms_norm_setup(ctx, inputs, output):
        _res, _delta, w, scale, _eps = inputs
        x_out, _y, r = output
        ctx.save_for_backward(x_out, w, r)
        ctx.scale = float(scale)

    def _add_rms_norm_backward(ctx, dx_up, dy, _dr):
        x_out, w, r = ctx.saved_tensors
        if dx_up is None:
            dx_up = torch.zeros_like(x_out)
        if dy is None:
            dy = torch.zeros_like(x_out)
        dres, ddelta, dw = torch.ops.lyra.add_rms_norm_bwd(x_out, w, r, dx_up, dy, ctx.scale)
        return dres, ddelta, dw, None, None

    torch.library.register_autograd(
        "lyra::add_rms_norm_fwd", _add_rms_norm_backward, setup_context=_add_rms_norm_setup
    )

    # --- Combined QK-Norm + RoPE (1 launch for BOTH Q and K!) ---
    @torch.library.custom_op("lyra::qk_norm_rope_fwd", mutates_args=())
    def _op_qk_norm_rope_fwd(
        q: torch.Tensor, k: torch.Tensor, qw: torch.Tensor, kw: torch.Tensor,
        cos: torch.Tensor, sin: torch.Tensor, eps: float,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return _launch_qk_norm_rope_fwd(q, k, qw, kw, cos, sin, eps)

    @_op_qk_norm_rope_fwd.register_fake
    def _(
        q: torch.Tensor, k: torch.Tensor, qw: torch.Tensor, kw: torch.Tensor,
        cos: torch.Tensor, sin: torch.Tensor, eps: float,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, Hq, hd = q.shape
        Hkv = k.size(2)
        return (
            q.new_empty((B, Hq, T, hd)),
            k.new_empty((B, Hkv, T, hd)),
            q.new_empty((B, T, Hq), dtype=torch.float32),
            k.new_empty((B, T, Hkv), dtype=torch.float32),
        )

    @torch.library.custom_op("lyra::qk_norm_rope_bwd", mutates_args=())
    def _op_qk_norm_rope_bwd(
        q: torch.Tensor, k: torch.Tensor, qw: torch.Tensor, kw: torch.Tensor,
        cos: torch.Tensor, sin: torch.Tensor,
        qr: torch.Tensor, kr: torch.Tensor,
        dqo: torch.Tensor, dko: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return _launch_qk_norm_rope_bwd(q, k, qw, kw, cos, sin, qr, kr, dqo, dko)

    @_op_qk_norm_rope_bwd.register_fake
    def _(
        q: torch.Tensor, k: torch.Tensor, qw: torch.Tensor, kw: torch.Tensor,
        cos: torch.Tensor, sin: torch.Tensor,
        qr: torch.Tensor, kr: torch.Tensor,
        dqo: torch.Tensor, dko: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return q.new_empty(q.shape), k.new_empty(k.shape), torch.empty_like(qw), torch.empty_like(kw)

    def _qk_norm_rope_setup(ctx, inputs, output):
        q, k, qw, kw, cos, sin, _eps = inputs
        _qo, _ko, qr, kr = output
        ctx.save_for_backward(q, k, qw, kw, cos, sin, qr, kr)

    def _qk_norm_rope_backward(ctx, dqo, dko, _dqr, _dkr):
        q, k, qw, kw, cos, sin, qr, kr = ctx.saved_tensors
        dq, dk, dqw, dkw = torch.ops.lyra.qk_norm_rope_bwd(q, k, qw, kw, cos, sin, qr, kr, dqo, dko)
        return dq, dk, dqw, dkw, None, None, None

    torch.library.register_autograd(
        "lyra::qk_norm_rope_fwd", _qk_norm_rope_backward, setup_context=_qk_norm_rope_setup
    )

    # --- SwiGLU (unfused g, u — only used by triton-all) ---
    @torch.library.custom_op("lyra::swiglu_fwd", mutates_args=())
    def _op_swiglu_fwd(g: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        return _launch_swiglu_fwd(g, u)

    @_op_swiglu_fwd.register_fake
    def _(g: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        return torch.empty_like(g)

    @torch.library.custom_op("lyra::swiglu_bwd", mutates_args=())
    def _op_swiglu_bwd(
        g: torch.Tensor, u: torch.Tensor, do: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return _launch_swiglu_bwd(g, u, do)

    @_op_swiglu_bwd.register_fake
    def _(
        g: torch.Tensor, u: torch.Tensor, do: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return torch.empty_like(g), torch.empty_like(u)

    def _swiglu_setup(ctx, inputs, output):
        g, u = inputs
        ctx.save_for_backward(g, u)

    def _swiglu_backward(ctx, do):
        g, u = ctx.saved_tensors
        return torch.ops.lyra.swiglu_bwd(g, u, do)

    torch.library.register_autograd(
        "lyra::swiglu_fwd", _swiglu_backward, setup_context=_swiglu_setup
    )

    # --- SwiGLU (fused w12) ---
    @torch.library.custom_op("lyra::swiglu_w12_fwd", mutates_args=())
    def _op_swiglu_w12_fwd(gu: torch.Tensor) -> torch.Tensor:
        return _launch_swiglu_w12_fwd(gu)

    @_op_swiglu_w12_fwd.register_fake
    def _(gu: torch.Tensor) -> torch.Tensor:
        return gu.new_empty((*gu.shape[:-1], gu.size(-1) // 2))

    @torch.library.custom_op("lyra::swiglu_w12_bwd", mutates_args=())
    def _op_swiglu_w12_bwd(gu: torch.Tensor, do: torch.Tensor) -> torch.Tensor:
        return _launch_swiglu_w12_bwd(gu, do)

    @_op_swiglu_w12_bwd.register_fake
    def _(gu: torch.Tensor, do: torch.Tensor) -> torch.Tensor:
        return torch.empty_like(gu)

    def _swiglu_w12_setup(ctx, inputs, output):
        (gu,) = inputs
        ctx.save_for_backward(gu)

    def _swiglu_w12_backward(ctx, do):
        (gu,) = ctx.saved_tensors
        return torch.ops.lyra.swiglu_w12_bwd(gu, do)

    torch.library.register_autograd(
        "lyra::swiglu_w12_fwd", _swiglu_w12_backward, setup_context=_swiglu_w12_setup
    )


# =============================================================================
# Fallback autograd.Function wrappers (older PyTorch without custom_op)
# =============================================================================
if _HAS_TRITON and not _HAS_CUSTOM_OP:

    class _RMSNormFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, w, eps):
            y, r = _launch_rms_norm_fwd(x, w, eps)
            ctx.save_for_backward(x, w, r)
            return y

        @staticmethod
        def backward(ctx, dy):
            x, w, r = ctx.saved_tensors
            dx, dw = _launch_rms_norm_bwd(x, w, r, dy)
            return dx, dw, None

    class _AddRMSNormFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, res, delta, w, scale, eps):
            x_out, y, r = _launch_add_rms_norm_fwd(res, delta, w, scale, eps)
            ctx.save_for_backward(x_out, w, r)
            ctx.scale = float(scale)
            return x_out, y

        @staticmethod
        def backward(ctx, dx_up, dy):
            x_out, w, r = ctx.saved_tensors
            if dx_up is None:
                dx_up = torch.zeros_like(x_out)
            if dy is None:
                dy = torch.zeros_like(x_out)
            dres, ddelta, dw = _launch_add_rms_norm_bwd(x_out, w, r, dx_up, dy, ctx.scale)
            return dres, ddelta, dw, None, None

    class _QKNormRoPEFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, q, k, qw, kw, cos, sin, eps):
            qo, ko, qr, kr = _launch_qk_norm_rope_fwd(q, k, qw, kw, cos, sin, eps)
            ctx.save_for_backward(q, k, qw, kw, cos, sin, qr, kr)
            return qo, ko

        @staticmethod
        def backward(ctx, dqo, dko):
            q, k, qw, kw, cos, sin, qr, kr = ctx.saved_tensors
            dq, dk, dqw, dkw = _launch_qk_norm_rope_bwd(q, k, qw, kw, cos, sin, qr, kr, dqo, dko)
            return dq, dk, dqw, dkw, None, None, None

    class _SwiGLUFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, g, u):
            ctx.save_for_backward(g, u)
            return _launch_swiglu_fwd(g, u)

        @staticmethod
        def backward(ctx, do):
            g, u = ctx.saved_tensors
            return _launch_swiglu_bwd(g, u, do)

    class _SwiGLUW12Fn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, gu):
            ctx.save_for_backward(gu)
            return _launch_swiglu_w12_fwd(gu)

        @staticmethod
        def backward(ctx, do):
            (gu,) = ctx.saved_tensors
            return _launch_swiglu_w12_bwd(gu, do)


# =============================================================================
# Public API
# =============================================================================
def _is_triton_backend(backend: str) -> bool:
    return backend in ("triton", "triton-all")


def can_use_triton(x: torch.Tensor, dim: Optional[int] = None) -> bool:
    if not (_HAS_TRITON and x.is_cuda and x.dtype in (torch.bfloat16, torch.float16, torch.float32)):
        return False
    if dim is not None and dim > 8192:
        return False
    return True


def can_use_liger(x: torch.Tensor) -> bool:
    return _HAS_LIGER and x.is_cuda and x.dtype in (torch.bfloat16, torch.float16, torch.float32)


def _ref_rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    if hasattr(F, "rms_norm"):
        ww = w if w.dtype == x.dtype else w.to(x.dtype)
        return F.rms_norm(x, (x.size(-1),), ww, eps)
    xf = x.float()
    rms = xf.pow(2).mean(-1, keepdim=True).add(eps).rsqrt()
    return (xf * rms).to(x.dtype) * w.to(x.dtype)


def fused_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5, backend: str = "triton") -> torch.Tensor:
    if backend == "liger" and can_use_liger(x):
        w = weight if weight.dtype == x.dtype else weight.to(x.dtype)
        try:
            return _LigerRMSNormFn.apply(x, w, eps, 0.0, "llama", False)
        except TypeError:
            return _LigerRMSNormFn.apply(x, w, eps, 0.0, "llama")
    if _is_triton_backend(backend) and can_use_triton(x, x.size(-1)):
        w = weight if weight.dtype == x.dtype else weight.to(x.dtype)
        if _HAS_CUSTOM_OP:
            return torch.ops.lyra.rms_norm_fwd(x, w, float(eps))[0]
        return _RMSNormFn.apply(x, w, float(eps))
    return _ref_rms_norm(x, weight, eps)


def fused_add_rms_norm(
    res: torch.Tensor,
    delta: torch.Tensor,
    weight: torch.Tensor,
    scale: float,
    eps: float = 1e-5,
    backend: str = "triton",
) -> Tuple[torch.Tensor, torch.Tensor]:
    if _is_triton_backend(backend) and can_use_triton(res, res.size(-1)):
        d = delta if delta.dtype == res.dtype else delta.to(res.dtype)
        w = weight if weight.dtype == res.dtype else weight.to(res.dtype)
        if _HAS_CUSTOM_OP:
            x_out, y, _r = torch.ops.lyra.add_rms_norm_fwd(res, d, w, float(scale), float(eps))
            return x_out, y
        return _AddRMSNormFn.apply(res, d, w, float(scale), float(eps))
    x_out = res + delta * scale
    return x_out, fused_rms_norm(x_out, weight, eps, backend=backend)


def fused_qk_norm_rope(
    q: torch.Tensor,        # (B, T, Hq, hd)
    k: torch.Tensor,        # (B, T, Hkv, hd)
    qw: torch.Tensor,       # (hd,)
    kw: torch.Tensor,       # (hd,)
    cos: torch.Tensor,      # (T, hd//2) fp32
    sin: torch.Tensor,      # (T, hd//2) fp32
    eps: float = 1e-5,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Combined Q+K RMSNorm + RoPE: 1 launch, contiguous (B, H, T, hd) outputs."""
    hd = q.size(-1)
    if can_use_triton(q, hd) and hd % 2 == 0 and hd <= 256:
        qww = qw if qw.dtype == q.dtype else qw.to(q.dtype)
        kww = kw if kw.dtype == k.dtype else kw.to(k.dtype)
        if _HAS_CUSTOM_OP:
            qo, ko, _qr, _kr = torch.ops.lyra.qk_norm_rope_fwd(q, k, qww, kww, cos, sin, float(eps))
            return qo, ko
        return _QKNormRoPEFn.apply(q, k, qww, kww, cos, sin, float(eps))
    # Exact PyTorch fallback
    c = cos[None, None, :, :]
    s = sin[None, None, :, :]
    def _one(x, w):
        xn = _ref_rms_norm(x.transpose(1, 2), w, eps)
        xf = xn.float()
        x1, x2 = xf[..., :hd // 2], xf[..., hd // 2:]
        return torch.cat((x1 * c - x2 * s, x2 * c + x1 * s), dim=-1).to(dtype=xn.dtype)
    return _one(q, qw), _one(k, kw)


def fused_swiglu(gate: torch.Tensor, up: torch.Tensor, backend: str = "triton-all") -> torch.Tensor:
    if backend == "liger" and can_use_liger(gate):
        u = up if up.dtype == gate.dtype else up.to(gate.dtype)
        return _LigerSiLUMulFn.apply(gate, u)
    if backend == "triton-all" and can_use_triton(gate):
        u = up if up.dtype == gate.dtype else up.to(gate.dtype)
        if _HAS_CUSTOM_OP:
            return torch.ops.lyra.swiglu_fwd(gate, u)
        return _SwiGLUFn.apply(gate, u)
    return F.silu(gate) * up


def fused_swiglu_w12(gu: torch.Tensor, backend: str = "triton-all") -> torch.Tensor:
    if backend == "triton-all" and can_use_triton(gu) and gu.size(-1) % 2 == 0:
        if _HAS_CUSTOM_OP:
            return torch.ops.lyra.swiglu_w12_fwd(gu)
        return _SwiGLUW12Fn.apply(gu)
    g, u = gu.chunk(2, dim=-1)
    return fused_swiglu(g, u, backend=backend)


def status_string(backend: str) -> str:
    if backend == "off":
        return "off"
    if backend == "liger":
        return "liger (ON)" if _HAS_LIGER else "liger (NOT INSTALLED — falling back)"
    if backend in ("triton", "triton-all"):
        if not _HAS_TRITON:
            return f"{backend} (NOT INSTALLED — falling back)"
        mode = "custom_op" if _HAS_CUSTOM_OP else "autograd_fn"
        sw = "Inductor SwiGLU" if backend == "triton" else "Triton SwiGLU(4096x8)"
        return f"{backend} ({mode}, atomic-FP32 RMSNorm + Add+RMSNorm + 1-launch QK-Norm+RoPE + {sw})"
    return backend

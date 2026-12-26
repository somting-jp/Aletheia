"""rho1_score.py - Offline RHO-1 Selective Language Modeling token scorer.

Streams train_ids.bin sequentially through a reference checkpoint (and optional
student checkpoint for excess loss = student_nll - ref_nll), keeping only the top
--keep-frac tokens in an aligned int32 train_mask.bin inside --out-dir without
mutating the source dataset directory.

Example:
    python rho1_score.py --ckpt checkpoints/ref/best.pt --data-dir data/pretrain-en \
        --out-dir data/pretrain-en-rho1 --keep-frac 0.5 --block-size 512 --batch-size 4
"""
import argparse
import dataclasses
import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from model import GPT, GPTConfig


def load_model(ckpt_path: Path, device: torch.device, dtype: torch.dtype) -> Tuple[GPT, dict]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict) or "model" not in ckpt or "cfg" not in ckpt:
        raise SystemExit(f"Invalid Aletheia checkpoint: {ckpt_path}")
    fields = {f.name for f in dataclasses.fields(GPTConfig)}
    cfg = GPTConfig(**{k: v for k, v in ckpt["cfg"].items() if k in fields})
    model = GPT(cfg)
    clean_sd = {k.replace("_orig_mod.", ""): v for k, v in ckpt["model"].items()}
    model.load_state_dict(clean_sd, strict=True)
    model.to(device=device, dtype=dtype).eval()
    return model, ckpt["cfg"]


@torch.no_grad()
def token_nll(model: GPT, x: torch.Tensor, y: torch.Tensor, chunk_size: int = 1024) -> torch.Tensor:
    """Compute per-token NLL (B, T) in FP32 without materializing full (B*T, V) logits."""
    h = model.wte(x)
    if model.wpe is not None:
        h = h + model.wpe(torch.arange(x.size(1), device=x.device))
    if getattr(model, "mhc_streams", 1) > 1:
        h = h.unsqueeze(2).expand(x.size(0), x.size(1), model.mhc_streams, h.size(-1)).contiguous()
    for blk in model.blocks:
        h = blk(h)
    if getattr(model, "mhc_streams", 1) > 1:
        h = h.mean(dim=2)
    h = model.ln_f(h)
    h_flat = h.reshape(-1, h.size(-1))
    y_flat = y.reshape(-1)
    losses = torch.empty(y_flat.size(0), device=x.device, dtype=torch.float32)
    for i in range(0, h_flat.size(0), chunk_size):
        lg = model.lm_head(h_flat[i:i + chunk_size]).float()
        losses[i:i + chunk_size] = F.cross_entropy(lg, y_flat[i:i + chunk_size], reduction="none")
    return losses.view(x.shape)


def _check_vocab(cfg: dict, data_meta: dict, label: str) -> None:
    if int(cfg["vocab_size"]) != int(data_meta["vocab_size"]):
        raise SystemExit(
            f"[rho1] vocab mismatch for {label}: model={cfg['vocab_size']} vs data={data_meta['vocab_size']}"
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="reference model .pt checkpoint")
    ap.add_argument("--student-ckpt", default=None,
                    help="optional student .pt checkpoint (uses excess loss = student_nll - ref_nll)")
    ap.add_argument("--data-dir", required=True, help="source prepared dataset dir")
    ap.add_argument("--out-dir", required=True, help="destination dir with masked meta.json + train_mask.bin")
    ap.add_argument("--keep-frac", type=float, default=0.5, help="fraction of tokens kept (0 < f <= 1)")
    ap.add_argument("--block-size", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=0,
                    help="optional cap for fast A/B runs (0 = score entire train_ids.bin)")
    ap.add_argument("--score-sample-size", type=int, default=2_000_000,
                    help="tokens sampled to estimate global quantile threshold accurately")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    if not (0.0 < args.keep_frac <= 1.0):
        ap.error("--keep-frac must be in (0, 1]")
    if args.block_size < 2 or args.batch_size < 1:
        ap.error("--block-size must be >= 2 and --batch-size >= 1")

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = data_dir / "meta.json"
    if not meta_path.is_file():
        raise SystemExit(f"Missing {meta_path}")
    meta: Dict = json.loads(meta_path.read_text(encoding="utf-8"))

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else
                          ("cpu" if args.device == "auto" else args.device))
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32

    ref_model, ref_cfg = load_model(Path(args.ckpt), device, dtype)
    _check_vocab(ref_cfg, meta, "reference")
    stu_model: Optional[GPT] = None
    if args.student_ckpt:
        stu_model, stu_cfg = load_model(Path(args.student_ckpt), device, dtype)
        _check_vocab(stu_cfg, meta, "student")
        print("[rho1] scoring excess loss = student_nll - ref_nll", flush=True)
    else:
        print("[rho1] scoring reference NLL (higher loss = harder/higher-surprise tokens kept)", flush=True)

    train_ids_path = data_dir / "train_ids.bin"
    total_tokens = os.path.getsize(train_ids_path) // 4
    if args.max_tokens > 0:
        total_tokens = min(total_tokens, args.max_tokens)
    ids_mm = np.memmap(str(train_ids_path), dtype=np.int32, mode="r", shape=(total_tokens,))

    # Pass 1: score bounded random chunks (or all if small) to find the exact quantile threshold
    bs = args.block_size
    b = args.batch_size
    sample_tokens = min(total_tokens - 1, args.score_sample_size)
    score_path = out_dir / ".rho1_scores.f16"
    scores_mm = np.memmap(str(score_path), dtype=np.float16, mode="w+", shape=(total_tokens,))
    scores_mm[0] = 0.0

    # Score sequentially in non-overlapping windows so every position 1..total_tokens-1 gets one exact score
    pos = 0
    done_blocks = 0
    while pos + 1 < total_tokens:
        xs, ys, spans = [], [], []
        for _ in range(b):
            if pos + 1 >= total_tokens:
                break
            end = min(pos + bs, total_tokens - 1)
            seg_len = end - pos
            if seg_len <= 0:
                break
            x_arr = np.zeros(bs, dtype=np.int64)
            y_arr = np.zeros(bs, dtype=np.int64)
            x_arr[:seg_len] = ids_mm[pos:end]
            y_arr[:seg_len] = ids_mm[pos + 1:end + 1]
            xs.append(x_arr)
            ys.append(y_arr)
            spans.append((pos + 1, seg_len))
            pos = end
        if not xs:
            break
        xt = torch.from_numpy(np.stack(xs)).to(device)
        yt = torch.from_numpy(np.stack(ys)).to(device)
        with torch.autocast("cuda", dtype=dtype) if device.type == "cuda" else torch.autocast("cpu", enabled=False):
            ref_nll = token_nll(ref_model, xt, yt)
            sc = (token_nll(stu_model, xt, yt) - ref_nll) if stu_model is not None else ref_nll
        sc_np = sc.cpu().numpy().astype(np.float16)
        for bi, (dst_start, seg_len) in enumerate(spans):
            scores_mm[dst_start:dst_start + seg_len] = sc_np[bi, :seg_len]
        done_blocks += 1
        if done_blocks % 200 == 0:
            print(f"[rho1] scored {pos:,}/{total_tokens:,} tokens ({100.0 * pos / total_tokens:.1f}%)", flush=True)
    scores_mm.flush()

    # Estimate global threshold via uniform sample to stay low-RAM
    rng = np.random.default_rng(1234)
    if total_tokens - 1 <= sample_tokens:
        samp = np.asarray(scores_mm[1:], dtype=np.float32)
    else:
        idx = rng.integers(1, total_tokens, size=sample_tokens, dtype=np.int64)
        samp = np.asarray(scores_mm[idx], dtype=np.float32)
    thr = float(np.quantile(samp, 1.0 - args.keep_frac))
    del samp

    # Pass 2: write int32 train_mask.bin in sequential chunks
    mask_path = out_dir / "train_mask.bin"
    mask_mm = np.memmap(str(mask_path), dtype=np.int32, mode="w+", shape=(total_tokens,))
    chunk = 4_000_000
    kept_total = 0
    for start in range(0, total_tokens, chunk):
        end = min(start + chunk, total_tokens)
        m = (np.asarray(scores_mm[start:end], dtype=np.float32) >= thr).astype(np.int32)
        if start == 0:
            m[0] = 0
        mask_mm[start:end] = m
        kept_total += int(m.sum())
    mask_mm.flush()
    del scores_mm, mask_mm
    score_path.unlink(missing_ok=True)

    # Link/copy untouched files so out_dir is immediately usable as --data-dir
    for name in ("train_ids.bin", "val_ids.bin", "val_mask.bin", "tok.model"):
        src_f = data_dir / name
        dst_f = out_dir / name
        if src_f.exists() and not dst_f.exists() and src_f.resolve() != dst_f.resolve():
            try:
                os.symlink(src_f.resolve(), dst_f)
            except OSError:
                shutil.copy2(src_f, dst_f)

    out_meta = dict(meta)
    out_meta["train_tokens"] = int(total_tokens)
    out_meta["masked"] = True
    out_meta["rho1"] = {
        "keep_frac": args.keep_frac,
        "actual_keep_frac": round(kept_total / max(1, total_tokens), 5),
        "threshold": round(thr, 5),
        "mode": "excess_loss" if stu_model is not None else "ref_nll",
        "ref_ckpt": str(args.ckpt),
        "tok_sha256": hashlib.sha256((data_dir / "tok.model").read_bytes()).hexdigest()
        if (data_dir / "tok.model").is_file() else None,
    }
    (out_dir / "meta.json").write_text(json.dumps(out_meta, indent=2) + "\n", encoding="utf-8")
    print(f"[rho1] done: kept {kept_total:,}/{total_tokens:,} tokens "
          f"({100.0 * kept_total / max(1, total_tokens):.2f}%), threshold={thr:.4f} -> {out_dir}")


if __name__ == "__main__":
    main()

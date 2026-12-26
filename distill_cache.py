"""distill_cache.py - Offline top-K teacher logit cache for KL distillation.

Enforces strict tokenizer match (vocab_size + tok.model SHA-256) between teacher
and student dataset so KL divergence is never computed across mismatched vocabs.
Stores compact topk_ids.bin (uint16 or int32) + topk_logits.bin (float16) aligned
1:1 with train_ids.bin.

Example:
    python distill_cache.py --teacher checkpoints/teacher/best.pt \
        --data-dir data/pretrain-en --out-dir data/distill-en-k16 --top-k 16
"""
import argparse
import dataclasses
import hashlib
import json
import os
from pathlib import Path
from typing import Dict

import numpy as np
import torch

from model import GPT, GPTConfig


def load_teacher(ckpt_path: Path, device: torch.device, dtype: torch.dtype):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict) or "model" not in ckpt or "cfg" not in ckpt:
        raise SystemExit(f"Invalid Aletheia teacher checkpoint: {ckpt_path}")
    fields = {f.name for f in dataclasses.fields(GPTConfig)}
    cfg = GPTConfig(**{k: v for k, v in ckpt["cfg"].items() if k in fields})
    model = GPT(cfg)
    clean_sd = {k.replace("_orig_mod.", ""): v for k, v in ckpt["model"].items()}
    model.load_state_dict(clean_sd, strict=True)
    model.to(device=device, dtype=dtype).eval()
    return model, ckpt["cfg"]


@torch.no_grad()
def forward_topk(model: GPT, x: torch.Tensor, top_k: int, chunk_size: int = 1024):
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
    n = h_flat.size(0)
    out_ids = torch.empty((n, top_k), device=x.device, dtype=torch.int64)
    out_vals = torch.empty((n, top_k), device=x.device, dtype=torch.float16)
    for i in range(0, n, chunk_size):
        lg = model.lm_head(h_flat[i:i + chunk_size]).float()
        vals, idx = torch.topk(lg, k=top_k, dim=-1)
        out_ids[i:i + chunk_size] = idx
        out_vals[i:i + chunk_size] = vals.to(torch.float16)
    return out_ids.view(x.size(0), x.size(1), top_k), out_vals.view(x.size(0), x.size(1), top_k)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True, help="teacher .pt checkpoint (must share student tok.model)")
    ap.add_argument("--teacher-tok", default=None, help="optional teacher tok.model path for SHA-256 verification")
    ap.add_argument("--data-dir", required=True, help="student prepared dataset dir")
    ap.add_argument("--out-dir", required=True, help="output directory for topk_ids.bin / topk_logits.bin")
    ap.add_argument("--top-k", type=int, default=16)
    ap.add_argument("--block-size", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=0, help="optional cap for fast A/B tests (0 = full)")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    if args.top_k < 2:
        ap.error("--top-k must be >= 2")
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = data_dir / "meta.json"
    if not meta_path.is_file():
        raise SystemExit(f"[distill] missing {meta_path}; prepare data with data.py first")
    train_ids_check = data_dir / "train_ids.bin"
    if not train_ids_check.is_file():
        raise SystemExit(f"[distill] missing {train_ids_check}; prepare data with data.py first")
    meta: Dict = json.loads(meta_path.read_text(encoding="utf-8"))
    stu_tok_path = data_dir / "tok.model"
    if not stu_tok_path.is_file():
        raise SystemExit(f"Missing student tokenizer: {stu_tok_path}")
    stu_sha = hashlib.sha256(stu_tok_path.read_bytes()).hexdigest()
    if args.teacher_tok:
        tea_tok_path = Path(args.teacher_tok)
        if not tea_tok_path.is_file():
            raise SystemExit(f"Missing teacher tokenizer: {tea_tok_path}")
        tea_sha = hashlib.sha256(tea_tok_path.read_bytes()).hexdigest()
        if tea_sha != stu_sha:
            raise SystemExit(
                "[distill] BLOCKED: teacher tok.model SHA-256 does not match student tok.model. "
                "Cannot cache aligned token logits across mismatched tokenizers."
            )

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else
                          ("cpu" if args.device == "auto" else args.device))
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    teacher, tcfg = load_teacher(Path(args.teacher), device, dtype)
    vocab = int(tcfg["vocab_size"])
    if vocab != int(meta["vocab_size"]):
        raise SystemExit(
            f"[distill] BLOCKED: vocab mismatch — teacher={vocab} vs dataset={meta['vocab_size']}."
        )
    if args.top_k > vocab:
        raise SystemExit(f"--top-k {args.top_k} > vocab_size {vocab}")

    train_ids_path = data_dir / "train_ids.bin"
    total_tokens = os.path.getsize(train_ids_path) // 4
    if args.max_tokens > 0:
        total_tokens = min(total_tokens, args.max_tokens)
    id_dtype = np.uint16 if vocab <= 65535 else np.int32
    ids_mm = np.memmap(str(train_ids_path), dtype=np.int32, mode="r", shape=(total_tokens,))
    topk_ids_mm = np.memmap(str(out_dir / "topk_ids.bin"), dtype=id_dtype, mode="w+", shape=(total_tokens, args.top_k))
    topk_log_mm = np.memmap(str(out_dir / "topk_logits.bin"), dtype=np.float16, mode="w+", shape=(total_tokens, args.top_k))

    pos = 0
    step = 0
    bs, b = args.block_size, args.batch_size
    while pos + 1 < total_tokens:
        xs, spans = [], []
        for _ in range(b):
            if pos + 1 >= total_tokens:
                break
            end = min(pos + bs, total_tokens - 1)
            seg_len = end - pos
            if seg_len <= 0:
                break
            arr = np.zeros(bs, dtype=np.int64)
            arr[:seg_len] = ids_mm[pos:end]
            xs.append(arr)
            spans.append((pos + 1, seg_len))
            pos = end
        if not xs:
            break
        xt = torch.from_numpy(np.stack(xs)).to(device)
        with torch.autocast("cuda", dtype=dtype) if device.type == "cuda" else torch.autocast("cpu", enabled=False):
            ti, tl = forward_topk(teacher, xt, args.top_k)
        ti_np = ti.cpu().numpy().astype(id_dtype)
        tl_np = tl.cpu().numpy()
        for bi, (dst_start, seg_len) in enumerate(spans):
            topk_ids_mm[dst_start:dst_start + seg_len] = ti_np[bi, :seg_len]
            topk_log_mm[dst_start:dst_start + seg_len] = tl_np[bi, :seg_len]
        step += 1
        if step % 200 == 0:
            print(f"[distill] cached {pos:,}/{total_tokens:,} tokens ({100.0 * pos / total_tokens:.1f}%)", flush=True)

    topk_ids_mm.flush()
    topk_log_mm.flush()
    bytes_total = total_tokens * args.top_k * (np.dtype(id_dtype).itemsize + 2)
    out_meta = {
        "teacher_id": str(args.teacher),
        "vocab_size": vocab,
        "top_k": args.top_k,
        "id_dtype": "uint16" if id_dtype == np.uint16 else "int32",
        "num_tokens": int(total_tokens),
        "tok_sha256": stu_sha,
        "size_gb": round(bytes_total / 1e9, 3),
    }
    (out_dir / "meta.json").write_text(json.dumps(out_meta, indent=2) + "\n", encoding="utf-8")
    print(f"[distill] done: {total_tokens:,} tokens, top_k={args.top_k}, "
          f"~{bytes_total / 1e9:.2f} GB -> {out_dir}")


if __name__ == "__main__":
    main()

"""prune_minitron.py - Minitron-style structural depth/width pruning for Aletheia .pt checkpoints.

Computes activation-magnitude importance on a small calibration slice of train_ids.bin,
then prunes middle transformer blocks (--target-layers) and/or SwiGLU MLP hidden
channels (--target-mlp-hidden, rounded to a multiple of 256 for Tensor Cores).
Supports both fuse_mlp=True (w12) and fuse_mlp=False (w1/w2) plus tied embeddings.

NOTE: Review the upstream license of any base weights you prune or redistribute.

Example:
    python prune_minitron.py --ckpt checkpoints/base/best.pt --data-dir data/pretrain-en \
        --target-layers 24 --target-mlp-hidden 2816 --out checkpoints/pruned.pt
    python train.py --init-from checkpoints/pruned.pt --data-dir data/pretrain-en \
        --ckpt-dir checkpoints/healed --preset 287m --tokens 5e8 --fuse-mlp
"""
import argparse
import dataclasses
import os
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F

from model import GPT, GPTConfig


def resolve_old_hidden(cfg: GPTConfig) -> int:
    if cfg.mlp_hidden > 0:
        return int(cfg.mlp_hidden)
    hidden = int(8 * cfg.n_embd / 3)
    return 256 * ((hidden + 255) // 256)


@torch.no_grad()
def score_importance(
    model: GPT,
    ids_path: Path,
    block_size: int,
    n_batches: int,
    batch_size: int,
    device: torch.device,
):
    n_tok = os.path.getsize(ids_path) // 4
    mm = np.memmap(str(ids_path), dtype=np.int32, mode="r", shape=(n_tok,))
    rng = np.random.default_rng(42)

    old_h = resolve_old_hidden(model.cfg)
    layer_scores = torch.zeros(model.cfg.n_layer, dtype=torch.float64, device=device)
    mlp_scores = torch.zeros((model.cfg.n_layer, old_h), dtype=torch.float64, device=device)

    hooks = []
    for li, blk in enumerate(model.blocks):
        def make_blk_hook(idx: int):
            def _hook(_mod, inp, out):
                x_in = inp[0].float()
                x_out = out[0].float() if isinstance(out, tuple) else out.float()
                layer_scores[idx] += (x_out - x_in).abs().mean().double()
            return _hook

        def make_mlp_hook(idx: int):
            def _hook(_mod, inp, _out):
                mlp_scores[idx] += inp[0].float().abs().mean(dim=(0, 1)).double()
            return _hook

        hooks.append(blk.register_forward_hook(make_blk_hook(li)))
        hooks.append(blk.mlp.w3.register_forward_hook(make_mlp_hook(li)))

    try:
        for _ in range(n_batches):
            starts = rng.integers(0, max(1, n_tok - block_size - 1), size=(batch_size,))
            x = torch.from_numpy(np.stack([mm[int(s):int(s) + block_size] for s in starts]).astype(np.int64)).to(device)
            model(x)
    finally:
        for hk in hooks:
            hk.remove()

    return layer_scores.cpu(), mlp_scores.cpu()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="source Aletheia .pt checkpoint")
    ap.add_argument("--data-dir", required=True, help="prepared dataset dir with train_ids.bin for calibration")
    ap.add_argument("--out", required=True, help="output pruned .pt checkpoint path")
    ap.add_argument("--target-layers", type=int, default=0, help="0 = keep all layers")
    ap.add_argument("--target-mlp-hidden", type=int, default=0, help="0 = keep MLP width (multiple of 256 recommended)")
    ap.add_argument("--calib-batches", type=int, default=8)
    ap.add_argument("--calib-batch-size", type=int, default=2)
    ap.add_argument("--calib-block-size", type=int, default=512)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    print("[prune] NOTE: Verify the upstream license of the source weights before redistributing pruned outputs.")
    ckpt_path = Path(args.ckpt)
    if not ckpt_path.is_file():
        raise SystemExit(f"[prune] checkpoint not found: {ckpt_path}")
    ids_check = Path(args.data_dir) / "train_ids.bin"
    if not ids_check.is_file():
        raise SystemExit(f"[prune] missing {ids_check}; prepare data with data.py first")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict) or "model" not in ckpt or "cfg" not in ckpt:
        raise SystemExit(f"Invalid Aletheia checkpoint: {args.ckpt}")
    fields = {f.name for f in dataclasses.fields(GPTConfig)}
    old_cfg = GPTConfig(**{k: v for k, v in ckpt["cfg"].items() if k in fields})
    old_h = resolve_old_hidden(old_cfg)

    tgt_layers = args.target_layers or old_cfg.n_layer
    tgt_h = args.target_mlp_hidden or old_h
    if not (2 <= tgt_layers <= old_cfg.n_layer):
        ap.error(f"--target-layers must be between 2 and {old_cfg.n_layer}")
    if not (1 <= tgt_h <= old_h):
        ap.error(f"--target-mlp-hidden must be between 1 and {old_h}")
    if tgt_h % 256 != 0:
        print(f"[prune] WARNING: target_mlp_hidden={tgt_h} is not a multiple of 256 (slower Tensor Cores)")

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else
                          ("cpu" if args.device == "auto" else args.device))
    model = GPT(old_cfg)
    clean_sd = {k.replace("_orig_mod.", ""): v for k, v in ckpt["model"].items()}
    model.load_state_dict(clean_sd, strict=True)
    orig_dtype = next(iter(clean_sd.values())).dtype
    model.to(device=device, dtype=torch.float32).eval()

    layer_scores, mlp_scores = score_importance(
        model,
        Path(args.data_dir) / "train_ids.bin",
        min(args.calib_block_size, old_cfg.block_size),
        args.calib_batches,
        args.calib_batch_size,
        device,
    )

    # Always keep first and last blocks; keep highest-importance middle blocks in original order
    if tgt_layers == old_cfg.n_layer:
        keep_layers: List[int] = list(range(old_cfg.n_layer))
    else:
        mid_k = tgt_layers - 2
        mid_scores = [(float(layer_scores[i]), i) for i in range(1, old_cfg.n_layer - 1)]
        mid_scores.sort(key=lambda pair: pair[0], reverse=True)
        keep_mid = sorted(i for _, i in mid_scores[:mid_k])
        keep_layers = [0, *keep_mid, old_cfg.n_layer - 1]

    new_cfg_dict = dataclasses.asdict(old_cfg)
    new_cfg_dict["n_layer"] = tgt_layers
    new_cfg_dict["mlp_hidden"] = tgt_h if args.target_mlp_hidden else old_cfg.mlp_hidden

    new_sd: Dict[str, torch.Tensor] = {}
    for k, v in clean_sd.items():
        if not k.startswith("blocks."):
            new_sd[k] = v.clone()

    for new_i, old_i in enumerate(keep_layers):
        prefix_old = f"blocks.{old_i}."
        prefix_new = f"blocks.{new_i}."
        if tgt_h == old_h:
            keep_ch = None
        else:
            keep_ch = torch.topk(mlp_scores[old_i], k=tgt_h).indices.sort().values.cpu()

        for k, v in clean_sd.items():
            if not k.startswith(prefix_old):
                continue
            rel = k[len(prefix_old):]
            if keep_ch is not None and rel == "mlp.w12.weight":
                gate = v[:old_h][keep_ch]
                up = v[old_h:][keep_ch]
                new_sd[prefix_new + rel] = torch.cat([gate, up], dim=0).contiguous()
            elif keep_ch is not None and rel in ("mlp.w1.weight", "mlp.w2.weight"):
                new_sd[prefix_new + rel] = v[keep_ch].contiguous()
            elif keep_ch is not None and rel == "mlp.w3.weight":
                new_sd[prefix_new + rel] = v[:, keep_ch].contiguous()
            else:
                new_sd[prefix_new + rel] = v.clone()

    # Sanity forward check on CPU in original layout
    new_cfg = GPTConfig(**new_cfg_dict)
    pruned_model = GPT(new_cfg)
    pruned_model.load_state_dict(new_sd, strict=True)
    with torch.no_grad():
        test_x = torch.randint(0, new_cfg.vocab_size, (1, min(16, new_cfg.block_size)))
        test_logits, _ = pruned_model(test_x)
        assert test_logits.shape == (1, test_x.size(1), new_cfg.vocab_size)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = str(out_path) + ".tmp"
    torch.save({
        "model": {k: v.to(orig_dtype) for k, v in new_sd.items()},
        "cfg": new_cfg_dict,
        "mhc_streams": int(new_cfg.mhc_streams),
        "step": 0,
        "best_val": float("inf"),
    }, tmp_path)
    os.replace(tmp_path, out_path)
    print(f"[prune] saved {out_path}: {old_cfg.n_layer}L/{old_h}H -> {tgt_layers}L/{tgt_h}H "
          f"(kept layers={keep_layers}, params={pruned_model.num_params():,})")


if __name__ == "__main__":
    main()

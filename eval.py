"""Held-out perplexity on the TinyStories validation set.

Reproduces the reported number: val loss 1.680 nats/tok, perplexity 5.364, bits/tok 2.423.

Usage:
    python eval.py --weights model.safetensors --val_bin val.bin
    python eval.py --hub Zayed024/tinystories-10m-jax --val_bin val.bin
    python eval.py --weights model.safetensors --val_bin val.bin --max_windows 2048   # fast subset
"""
import argparse

import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx

from model import Config, TinyLM, load_safetensors


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="model.safetensors")
    ap.add_argument("--hub", default=None)
    ap.add_argument("--val_bin", default="val.bin", help="uint16 token bin (see train.py --tokenize)")
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--max_windows", type=int, default=0, help="0 = full set; else cap for a fast estimate")
    args = ap.parse_args()

    if args.hub:
        from huggingface_hub import hf_hub_download
        args.weights = hf_hub_download(args.hub, "model.safetensors")

    cfg = Config()
    ctx = cfg.context_len
    model = load_safetensors(TinyLM(cfg, nnx.Rngs(0)), args.weights)

    val = np.memmap(args.val_bin, dtype=np.uint16, mode="r")
    n_win = (len(val) - 1) // ctx
    if args.max_windows:
        n_win = min(n_win, args.max_windows)
    n_full = (n_win // args.bs) * args.bs        # drop partial last batch -> constant shape, jit once

    @nnx.jit
    def batch_nll_sum(model, batch):
        logits = model(batch[:, :-1])
        nll = optax.softmax_cross_entropy_with_integer_labels(logits, batch[:, 1:])
        return nll.sum()                          # sum, not mean -> exact token-weighting

    total_nll, total_tok = 0.0, 0
    for start in range(0, n_full, args.bs):
        wins = np.stack([np.asarray(val[i*ctx:i*ctx+ctx+1], dtype=np.int64)
                         for i in range(start, start + args.bs)])
        total_nll += float(batch_nll_sum(model, jnp.asarray(wins, dtype=jnp.int32)))
        total_tok += args.bs * ctx
        if (start // args.bs) % 50 == 0:
            print(f"  {start}/{n_full} windows...")

    vl = total_nll / total_tok
    print("=" * 50)
    print(f"val tokens : {total_tok:,}")
    print(f"val loss   : {vl:.4f} nats/token")
    print(f"perplexity : {np.exp(vl):.3f}")
    print(f"bits/token : {vl/np.log(2):.4f}")


if __name__ == "__main__":
    main()

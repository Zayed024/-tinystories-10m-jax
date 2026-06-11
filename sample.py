"""Generate stories from a trained TinyStories-10M-JAX checkpoint.

Usage:
    python sample.py --prompt "Once upon a time" --temp 0.8 --top_k 40
    python sample.py --weights model.safetensors --tokenizer tokenizer.json
    python sample.py --hub Zayed024/tinystories-10m-jax        # pull weights+tokenizer from HF Hub
"""
import argparse

import jax
import jax.numpy as jnp
from flax import nnx
from tokenizers import Tokenizer

from model import Config, TinyLM, load_safetensors


def generate(model, tok, prompt, max_new=200, temp=0.8, top_k=40, seed=0):
    ctx = model.cfg.context_len
    eot = tok.token_to_id("<|endoftext|>")
    key = jax.random.PRNGKey(seed)
    idx = jnp.array(tok.encode(prompt).ids, dtype=jnp.int32)[None, :]
    for _ in range(max_new):
        logits = model(idx[:, -ctx:])[:, -1, :] / temp        # eager forward (fine on CPU)
        v, _ = jax.lax.top_k(logits, top_k)
        logits = jnp.where(logits < v[:, -1:], -jnp.inf, logits)
        key, sub = jax.random.split(key)
        nxt = jax.random.categorical(sub, logits, axis=-1)
        idx = jnp.concatenate([idx, nxt[:, None]], axis=1)
        if int(nxt[0]) == eot:
            break
    return tok.decode(idx[0].tolist())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="model.safetensors")
    ap.add_argument("--tokenizer", default="tokenizer.json")
    ap.add_argument("--hub", default=None, help="HF repo id; downloads weights+tokenizer")
    ap.add_argument("--prompt", default="Once upon a time")
    ap.add_argument("--temp", type=float, default=0.8)
    ap.add_argument("--top_k", type=int, default=40)
    ap.add_argument("--max_new", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if args.hub:
        from huggingface_hub import hf_hub_download
        args.weights = hf_hub_download(args.hub, "model.safetensors")
        args.tokenizer = hf_hub_download(args.hub, "tokenizer.json")

    cfg = Config()
    model = load_safetensors(TinyLM(cfg, nnx.Rngs(0)), args.weights)
    tok = Tokenizer.from_file(args.tokenizer)

    print(generate(model, tok, args.prompt, args.max_new, args.temp, args.top_k, args.seed))


if __name__ == "__main__":
    main()

"""Train TinyStories-10M-JAX from scratch.

Two phases:
  1. Tokenize TinyStories train/val splits to uint16 .bin files (run once):
       python train.py --tokenize --tokenizer tokenizer.json --save_dir .
  2. Train (resumable from Orbax checkpoints; re-run the same command to resume):
       python train.py --train_bin train.bin --val_bin val.bin --ckpt_dir ckpt

Reference run: 20,000 steps · batch 32 · context 512 · peak LR 6e-4 · single Colab T4
-> val loss 1.68. Checkpoints every 1000 steps; safe to kill and resume.
"""
import argparse
import os
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax
import orbax.checkpoint as ocp
from flax import nnx

from model import Config, TinyLM, param_count


def lm_loss(model, idx):
    logits = model(idx[:, :-1])                  # next-token: predict idx[:,t+1] from t
    return optax.softmax_cross_entropy_with_integer_labels(logits, idx[:, 1:]).mean()


def tokenize_split(tok, split, out_bin):
    from datasets import load_dataset
    if os.path.exists(out_bin):
        print(f"{out_bin} exists, skip"); return
    eot = tok.token_to_id("<|endoftext|>")
    ds = load_dataset("roneneldan/TinyStories", split=split, streaming=True)
    buf, n, texts = [], 0, []
    with open(out_bin, "wb") as f:
        def flush():
            nonlocal texts
            for enc in tok.encode_batch(texts):          # batched = multithreaded
                buf.extend(enc.ids); buf.append(eot)
            texts = []
        for ex in ds:
            texts.append(ex["text"])
            if len(texts) >= 1000: flush()
            if len(buf) >= 2_000_000:
                a = np.array(buf, dtype=np.uint16); a.tofile(f); n += len(a); buf.clear()
        flush()
        if buf:
            a = np.array(buf, dtype=np.uint16); a.tofile(f); n += len(a)
    print(f"{split}: wrote {n:,} tokens -> {out_bin}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenize", action="store_true", help="build train/val .bin then exit")
    ap.add_argument("--tokenizer", default="tokenizer.json")
    ap.add_argument("--save_dir", default=".")
    ap.add_argument("--train_bin", default="train.bin")
    ap.add_argument("--val_bin", default="val.bin")
    ap.add_argument("--ckpt_dir", default="ckpt")
    ap.add_argument("--total_steps", type=int, default=20000)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--peak_lr", type=float, default=6e-4)
    ap.add_argument("--ckpt_every", type=int, default=1000)
    ap.add_argument("--val_every", type=int, default=1000)
    ap.add_argument("--wandb", action="store_true")
    args = ap.parse_args()

    if args.tokenize:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(args.tokenizer)
        tokenize_split(tok, "train", os.path.join(args.save_dir, "train.bin"))
        tokenize_split(tok, "validation", os.path.join(args.save_dir, "val.bin"))
        return

    cfg = Config()
    ctx = cfg.context_len
    train_data = np.memmap(args.train_bin, dtype=np.uint16, mode="r")
    val_data = np.memmap(args.val_bin, dtype=np.uint16, mode="r")
    rng = np.random.default_rng(0)

    def get_batch(data):
        ix = rng.integers(0, len(data) - ctx - 1, size=args.bs)     # random offsets (nanoGPT-style)
        x = np.stack([np.asarray(data[i:i+ctx+1], dtype=np.int64) for i in ix])
        return jnp.asarray(x, dtype=jnp.int32)

    model = TinyLM(cfg, rngs=nnx.Rngs(0))
    print("params:", param_count(model))
    schedule = optax.warmup_cosine_decay_schedule(
        0.0, args.peak_lr, args.warmup, args.total_steps, args.peak_lr * 0.1)
    tx = optax.chain(optax.clip_by_global_norm(1.0),
                     optax.adamw(schedule, b1=0.9, b2=0.95, weight_decay=0.1))
    optimizer = nnx.ModelAndOptimizer(model, tx)

    mgr = ocp.CheckpointManager(
        os.path.abspath(args.ckpt_dir),
        options=ocp.CheckpointManagerOptions(max_to_keep=2, create=True))

    start_step = 0
    if mgr.latest_step() is not None:
        abs_state = nnx.state(nnx.eval_shape(lambda: nnx.ModelAndOptimizer(TinyLM(cfg, nnx.Rngs(0)), tx)))
        restored = mgr.restore(mgr.latest_step(), args=ocp.args.StandardRestore(abs_state))
        nnx.update(optimizer, restored)
        start_step = mgr.latest_step()
        print(f"RESUMED from step {start_step}")

    if args.wandb:
        import wandb
        wandb.init(project="tinystories-lm", name="10m-run1", id="10m-run1", resume="allow",
                   config=vars(args) | dict(arch=cfg.__dict__))

    @nnx.jit
    def train_step(model, optimizer, batch):
        loss, grads = nnx.value_and_grad(lambda m: lm_loss(m, batch))(model)
        optimizer.update(grads)
        return loss

    @nnx.jit
    def eval_step(model, batch):
        return lm_loss(model, batch)

    def val_loss(n=20):
        return float(np.mean([float(eval_step(model, get_batch(val_data))) for _ in range(n)]))

    t0 = time.time()
    for step in range(start_step, args.total_steps):
        loss = train_step(model, optimizer, get_batch(train_data))
        if step % 100 == 0:
            sps = (step - start_step + 1) / (time.time() - t0)
            print(f"step {step:6d}  loss {float(loss):.4f}  {sps:.2f} it/s")
            if args.wandb:
                import wandb; wandb.log({"train/loss": float(loss), "lr": float(schedule(step))}, step=step)
        if step % args.val_every == 0 and step > start_step:
            vl = val_loss(); print(f"  >> val loss: {vl:.4f}")
            if args.wandb:
                import wandb; wandb.log({"val/loss": vl}, step=step)
        if step % args.ckpt_every == 0 and step > start_step:
            mgr.save(step, args=ocp.args.StandardSave(nnx.state(optimizer)))
            mgr.wait_until_finished()

    mgr.save(args.total_steps, args=ocp.args.StandardSave(nnx.state(optimizer)))
    mgr.wait_until_finished()
    print(f"DONE. final val loss: {val_loss():.4f}")


if __name__ == "__main__":
    main()

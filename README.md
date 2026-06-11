# TinyStories-10M-JAX

A **~14.5M-parameter** (≈6.3M non-embedding) decoder-only transformer **trained from scratch in JAX / Flax NNX** on [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories), reproducing the setup of Eldan & Li (2023, [arXiv:2305.07759](https://arxiv.org/abs/2305.07759)) so the eval is directly comparable to their published baseline.

Not a fine-tune, not an API wrapper — the tokenizer, model, training loop, checkpointing and eval are all built from the primitives up.

🤗 **Weights:** [Zayed024/tinystories-10m-jax](https://huggingface.co/Zayed024/tinystories-10m-jax)

## Results — held-out TinyStories validation (4.64M tokens)

| metric | value |
|---|---|
| **val loss** | **1.680 nats/token** |
| **perplexity** | **5.364** |
| bits/token | 2.423 |

## Sample generations (temp=0.8, top-k=40)

```
Once upon a time, there was a little girl named Lily. She liked to travel to
faraway places. One day, she went on an adventure with her mom and dad. They
walked to a big building. It was ...
```

```
Lily found a magic key in the garden. She used the key to unlock the jar of
cookies. She was so happy!
```

## Architecture

Modern Llama/Mistral primitives, scaled down:

| | |
|---|---|
| d_model | 256 |
| layers | 6 |
| heads | 8 |
| d_ff | 1024 |
| context | 512 |
| positions | **RoPE** |
| norm | **RMSNorm** |
| activation | **SwiGLU** |
| embeddings | **tied** input/output |
| vocab | 32,000 (byte-level BPE, trained on TinyStories) |

## Training

- Optimizer: **AdamW** (β 0.9/0.95, weight-decay 0.1), global-norm grad clip 1.0
- Schedule: 1k-step linear warmup → cosine decay, peak LR 6e-4
- 20,000 steps · batch 32 · context 512 (~330M tokens seen)
- Hardware: a single **free Colab T4 GPU** (~1.5 it/s), Orbax checkpoints to Drive every 1k steps (fully resumable across the 12h session cap)

## Reproduce

```bash
pip install -r requirements.txt

# 1. tokenizer (vocab 32k byte-level BPE)
python train_tokenizer.py --out tokenizer.json

# 2. tokenize TinyStories -> uint16 .bin shards (run once)
python train.py --tokenize --tokenizer tokenizer.json --save_dir .

# 3. train (resumable — re-run the same command to continue from the last checkpoint)
python train.py --train_bin train.bin --val_bin val.bin --ckpt_dir ckpt --wandb

# 4. evaluate held-out perplexity
python eval.py --hub Zayed024/tinystories-10m-jax --val_bin val.bin

# 5. generate
python sample.py --hub Zayed024/tinystories-10m-jax --prompt "Once upon a time"
```

The full end-to-end run also lives in [`notebook.ipynb`](notebook.ipynb) (Colab, top-to-bottom).

## Repo layout

| file | what |
|---|---|
| `model.py` | Config, RoPE, attention, SwiGLU, RMSNorm, blocks, `TinyLM`, safetensors save/load |
| `train_tokenizer.py` | byte-level BPE training |
| `train.py` | tokenize-to-bin + resumable training loop (AdamW, cosine, Orbax, W&B) |
| `eval.py` | token-weighted held-out perplexity |
| `sample.py` | autoregressive generation (temp + top-k) |
| `notebook.ipynb` | the full Colab walkthrough |

## Notes

- Trained only on synthetic children's stories: coherent short English narratives, weak long-range consistency, **no factual/world knowledge**. Not a general-purpose model.
- With a 32k vocab, the tied embedding (8.2M params) dominates the parameter count; the transformer body is ~6.3M.

## References

- Eldan & Li, *TinyStories* — [arXiv:2305.07759](https://arxiv.org/abs/2305.07759)
- Karpathy, [nanoGPT](https://github.com/karpathy/nanoGPT) (architecture reference)
- [JAX Scaling Book](https://jax-ml.github.io/scaling-book/) · [Flax NNX docs](https://flax.readthedocs.io/)

## License

MIT

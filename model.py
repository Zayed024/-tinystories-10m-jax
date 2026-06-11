"""TinyStories-10M-JAX — model definition.

A ~14.5M-parameter (≈6.3M non-embedding) decoder-only transformer in JAX / Flax NNX.
Modern Llama/Mistral primitives, scaled down: RoPE · RMSNorm · SwiGLU · tied embeddings.
"""
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx


@dataclass
class Config:
    vocab_size: int = 32000
    d_model: int = 256
    n_layers: int = 6
    n_heads: int = 8
    d_ff: int = 1024
    context_len: int = 512
    rope_theta: float = 10000.0
    rms_eps: float = 1e-6


# ---- RoPE (half-rotation / GPT-NeoX convention) ----
def rope_tables(T, head_dim, theta):
    inv_freq = 1.0 / (theta ** (jnp.arange(0, head_dim, 2, dtype=jnp.float32) / head_dim))
    freqs = jnp.outer(jnp.arange(T, dtype=jnp.float32), inv_freq)          # [T, Dh/2]
    emb = jnp.concatenate([freqs, freqs], -1)                             # [T, Dh]
    return jnp.cos(emb)[None, :, None, :], jnp.sin(emb)[None, :, None, :]  # [1,T,1,Dh]


def rotate_half(x):
    x1, x2 = jnp.split(x, 2, axis=-1)
    return jnp.concatenate([-x2, x1], -1)


def apply_rope(x, cos, sin):     # x: [B,T,H,Dh]
    return x * cos + rotate_half(x) * sin


class Attention(nnx.Module):
    def __init__(self, cfg, rngs):
        self.n_heads, self.head_dim = cfg.n_heads, cfg.d_model // cfg.n_heads
        lin = lambda: nnx.Linear(cfg.d_model, cfg.d_model, use_bias=False, rngs=rngs)
        self.q, self.k, self.v, self.o = lin(), lin(), lin(), lin()

    def __call__(self, x, cos, sin, mask):
        B, T, _ = x.shape
        shp = (B, T, self.n_heads, self.head_dim)
        q = apply_rope(self.q(x).reshape(shp), cos, sin)
        k = apply_rope(self.k(x).reshape(shp), cos, sin)
        v = self.v(x).reshape(shp)
        out = nnx.dot_product_attention(q, k, v, mask=mask)   # scales by 1/sqrt(Dh)
        return self.o(out.reshape(B, T, -1))


class SwiGLU(nnx.Module):
    def __init__(self, cfg, rngs):
        self.gate = nnx.Linear(cfg.d_model, cfg.d_ff, use_bias=False, rngs=rngs)
        self.up   = nnx.Linear(cfg.d_model, cfg.d_ff, use_bias=False, rngs=rngs)
        self.down = nnx.Linear(cfg.d_ff, cfg.d_model, use_bias=False, rngs=rngs)

    def __call__(self, x):
        return self.down(nnx.silu(self.gate(x)) * self.up(x))


class Block(nnx.Module):
    def __init__(self, cfg, rngs):
        self.attn_norm = nnx.RMSNorm(cfg.d_model, epsilon=cfg.rms_eps, rngs=rngs)
        self.attn = Attention(cfg, rngs)
        self.ffn_norm = nnx.RMSNorm(cfg.d_model, epsilon=cfg.rms_eps, rngs=rngs)
        self.ffn = SwiGLU(cfg, rngs)

    def __call__(self, x, cos, sin, mask):
        x = x + self.attn(self.attn_norm(x), cos, sin, mask)   # pre-norm residual
        x = x + self.ffn(self.ffn_norm(x))
        return x


class TinyLM(nnx.Module):
    def __init__(self, cfg, rngs):
        self.cfg = cfg
        self.embed = nnx.Embed(cfg.vocab_size, cfg.d_model, rngs=rngs)
        self.blocks = [Block(cfg, rngs) for _ in range(cfg.n_layers)]
        self.final_norm = nnx.RMSNorm(cfg.d_model, epsilon=cfg.rms_eps, rngs=rngs)

    def __call__(self, idx):                 # idx: [B,T] int32
        B, T = idx.shape
        cos, sin = rope_tables(T, self.cfg.d_model // self.cfg.n_heads, self.cfg.rope_theta)
        mask = nnx.make_causal_mask(jnp.ones((B, T)))          # [B,1,T,T] bool
        x = self.embed(idx)
        for blk in self.blocks:
            x = blk(x, cos, sin, mask)
        return self.embed.attend(self.final_norm(x))           # tied weights -> [B,T,vocab]


def param_count(model):
    total = sum(p.size for p in jax.tree.leaves(nnx.state(model, nnx.Param)))
    embed = sum(p.size for p in jax.tree.leaves(nnx.state(model.embed, nnx.Param)))
    return dict(total=total, embedding=embed, body=total - embed)


# ---- safetensors serialization (device-agnostic; no Orbax topology issues) ----
def save_safetensors(model, path):
    from flax.traverse_util import flatten_dict
    from safetensors.numpy import save_file

    _, state = nnx.split(model)
    flat = flatten_dict(state.to_pure_dict())
    tensors = {".".join(map(str, k)): np.asarray(v) for k, v in flat.items()}
    save_file(tensors, path)
    return len(tensors)


def load_safetensors(template, path):
    """Load weights into a freshly constructed `template` model. Returns a new model."""
    from flax.traverse_util import unflatten_dict
    from safetensors.numpy import load_file

    raw = load_file(path)
    # int() on digit segments restores Python-list indices (blocks.0, blocks.1, ...)
    flat = {tuple(int(p) if p.isdigit() else p for p in k.split(".")): jnp.asarray(v)
            for k, v in raw.items()}
    graphdef, state = nnx.split(template)
    state.replace_by_pure_dict(unflatten_dict(flat))
    return nnx.merge(graphdef, state)

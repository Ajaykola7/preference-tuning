"""A small GPT: pre-norm, RMSNorm, rotary positions, SwiGLU feed-forward layers, tied embeddings."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class Config:
    vocab: int = 4097
    width: int = 256
    layers: int = 6
    heads: int = 8
    context: int = 256
    hidden: int = 688


class RMSNorm(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))

    def forward(self, x):
        return self.weight * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)


def rotary(x, cos, sin):
    """Rotate each pair (first half, second half) of every head's channels by a position-dependent angle (Su et al.,
    2021), so that a query and a key meet with an angle that depends only on how far apart they are."""
    a, b = x.chunk(2, -1)
    return torch.cat([a * cos - b * sin, a * sin + b * cos], -1)


class Attention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.heads = config.heads
        self.qkv = nn.Linear(config.width, 3 * config.width, bias=False)
        self.out = nn.Linear(config.width, config.width, bias=False)

    def forward(self, x, cos, sin):
        b, t, d = x.shape
        q, k, v = self.qkv(x).view(b, t, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        q, k = rotary(q, cos, sin), rotary(k, cos, sin)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.out(y.transpose(1, 2).reshape(b, t, d))


class Dense(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.gate = nn.Linear(config.width, config.hidden, bias=False)
        self.up = nn.Linear(config.width, config.hidden, bias=False)
        self.down = nn.Linear(config.hidden, config.width, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x)), {}


class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.norm1, self.norm2 = RMSNorm(config.width), RMSNorm(config.width)
        self.attention = Attention(config)
        self.ffn = Dense(config)

    def forward(self, x, cos, sin):
        x = x + self.attention(self.norm1(x), cos, sin)
        y, stats = self.ffn(self.norm2(x))
        return x + y, stats


class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.embed = nn.Embedding(config.vocab, config.width)
        self.blocks = nn.ModuleList(Block(config) for _ in range(config.layers))
        self.norm = RMSNorm(config.width)
        half = config.width // config.heads // 2
        angle = torch.arange(config.context)[:, None] * 10000.0 ** (-torch.arange(half) / half)
        self.register_buffer("cos", angle.cos(), persistent=False)
        self.register_buffer("sin", angle.sin(), persistent=False)
        for name, p in self.named_parameters():
            if p.dim() >= 2:
                nn.init.normal_(p, 0.0, 0.02 / (math.sqrt(2 * config.layers) if name.endswith(("out.weight", "down.weight")) else 1))

    def features(self, idx):
        """What the last block puts out (b, t, width), before the final norm, and each block's statistics."""
        t = idx.shape[1]
        x = self.embed(idx)
        stats = []
        for block in self.blocks:
            x, s = block(x, self.cos[:t], self.sin[:t])
            stats.append(s)
        return x, stats

    def unembed(self, x):
        """Logits over the vocabulary from features (..., width): the input embeddings, used the other way round."""
        return self.norm(x) @ self.embed.weight.T

    def forward(self, idx, targets=None):
        """Logits (b, t, vocab); with targets also the loss to minimise and its parts."""
        x, stats = self.features(idx)
        logits = self.unembed(x)
        if targets is None:
            return logits, None, stats
        cross = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), targets.reshape(-1))
        return logits, {"loss": cross, "cross_entropy": cross}, stats


def save(model, path, **extra):
    torch.save({"config": asdict(model.config), "state": {k: v.detach().cpu() for k, v in model.state_dict().items()}, **extra}, path)


def load(path, device="cpu"):
    stored = torch.load(path, map_location="cpu", weights_only=True)
    model = GPT(Config(**stored["config"]))
    model.load_state_dict(stored["state"])
    return model.to(device).eval(), stored

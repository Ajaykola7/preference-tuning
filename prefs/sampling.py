"""Batched sampling of continuations, and the log-probability a model gives to a continuation."""

from __future__ import annotations

import torch


@torch.no_grad()
def sample(model, prompts, steps, end, temperature=1.0, generator=None):
    """Continue every prompt (b, p) by up to `steps` tokens. Returns (tokens (b, p + steps), new (b,)): each row's count
    of new tokens, its end token included; everything after a row's end is filled with the end token."""
    length = prompts.shape[1]
    tokens = torch.cat([prompts, torch.full((len(prompts), steps), end, dtype=prompts.dtype, device=prompts.device)], 1)
    done = torch.zeros(len(prompts), dtype=torch.bool, device=prompts.device)
    new = torch.zeros(len(prompts), dtype=torch.long, device=prompts.device)
    for position in range(length, length + steps):
        probs = (next_logits(model, tokens, position) / temperature).softmax(-1)
        nxt = torch.multinomial(probs.cpu(), 1, generator=generator).to(prompts.device)[:, 0]
        nxt = torch.where(done, torch.full_like(nxt, end), nxt)
        new += ~done
        done |= nxt == end
        tokens[:, position] = nxt
    return tokens, new


def next_logits(model, tokens, position):
    """Logits (b, vocab) for the token at `position`, given the tokens before it.

    The whole buffer goes through the model every time and only one position is turned into logits. What stands
    after `position` cannot change the answer, because attention only looks back. Feeding the growing text instead
    gives the same numbers, but every step then has a new shape, and on an Apple GPU the memory kept for each
    shape adds up to many gigabytes over a batch of stories."""
    return model.unembed(model.features(tokens)[0][:, position - 1]).float()


def mask(prompt_length, new, total):
    """(b, total - 1) True where position i's prediction (of token i + 1) is one of the row's new tokens."""
    index = torch.arange(1, total, device=new.device)[None]
    return (index >= prompt_length) & (index < prompt_length + new[:, None])


def log_probability(model, tokens, new, prompt_length, each=False):
    """Sum over each row's new tokens of log p(token | everything before). each=True returns per-token values too."""
    logp = model(tokens[:, :-1])[0].float().log_softmax(-1).gather(-1, tokens[:, 1:, None])[..., 0]
    keep = mask(prompt_length, new, tokens.shape[1])
    total = (logp * keep).sum(1)
    return (total, logp, keep) if each else total

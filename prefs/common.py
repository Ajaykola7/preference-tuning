"""Shared by the scripts: prompts, scoring a batch with the hidden reader, devices."""

from __future__ import annotations

import os
import pathlib

import numpy as np
import torch

from . import annotator

ROOT = pathlib.Path(__file__).resolve().parent.parent
PROMPT, STEPS = 24, 96            # tokens of a story given to the model, and the most it may add


def pick_device():
    """The Apple or NVIDIA GPU if there is one; set DEVICE=cpu to override."""
    if os.environ.get("DEVICE"):
        return os.environ["DEVICE"]
    return "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"


def story_starts(tokens, end, count, limit=20_000_000):
    """The first PROMPT tokens of `count` stories that are longer than that."""
    begins = np.flatnonzero(np.asarray(tokens[:limit]) == end) + 1
    out = []
    for b in begins:
        piece = np.asarray(tokens[b:b + PROMPT]).astype(np.int64)
        if len(piece) == PROMPT and end not in piece:
            out.append(piece)
            if len(out) == count:
                break
    return torch.from_numpy(np.stack(out))


def judge(tokenizer, tokens, new):
    """The hidden reader's view of every row: (b, 3) speech, ending, variety."""
    rows = []
    for row, n in zip(tokens.cpu().tolist(), new.cpu().tolist()):
        added = row[PROMPT:PROMPT + n]
        ended = bool(added) and added[-1] == tokenizer.end
        rows.append(annotator.parts(tokenizer.decode(added[:-1] if ended else added), n, ended))
    return torch.tensor(rows)

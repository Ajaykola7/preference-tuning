"""The reader whose taste the model has to learn.

The reader likes a continuation that (1) has someone speaking, (2) brings the story to an end, neither too early nor
by running out of room, and (3) does not repeat itself. The learner never sees these rules or the scores: it sees only
which of two continuations a reader picked, and the reader's pick is noisy. Because the rules are known here, every
tuned model can be scored on what readers actually want, not on a learned stand-in for it.
"""

from __future__ import annotations

import math
import re

EARLIEST_END = 40                 # new tokens before which an ending is too abrupt to count
QUOTE = re.compile(r'"[^"]{3,}"')
WORD = re.compile(r"[a-z']+")


def parts(text, new_tokens, ended):
    """(speech, ending, variety), each from 0 to 1. text: the continuation; new_tokens: its length in tokens; ended:
    whether the model produced the end-of-story token within the budget."""
    speech = 1.0 if QUOTE.search(text) else 0.0
    ending = 1.0 if ended and new_tokens >= EARLIEST_END else 0.0
    words = WORD.findall(text.lower())
    triples = list(zip(words, words[1:], words[2:]))
    variety = len(set(triples)) / len(triples) if triples else 0.0
    return speech, ending, variety


def score(text, new_tokens, ended):
    return sum(parts(text, new_tokens, ended))


def prefers_first(score_a, score_b, rng, noise=0.5):
    """A noisy reader: picks the better continuation with probability sigmoid(difference / noise)."""
    return rng.random() < 1 / (1 + math.exp(-(score_a - score_b) / noise))

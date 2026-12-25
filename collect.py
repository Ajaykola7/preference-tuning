"""Collect the comparisons: for 6,000 story openings, two continuations from the starting model and a noisy reader's
choice between them. 500 more are kept aside to test the reward model.

    python3 collect.py            (after train_base.py; about 15 minutes on an Apple GPU)
"""

from __future__ import annotations

import argparse
import json
import pathlib
import random

import torch

from prefs import annotator, common, data, sampling
from prefs.model import load

ROOT = common.ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=pathlib.Path, default=data.DATA)
    parser.add_argument("--pairs", type=int, default=6500)
    parser.add_argument("--noise", type=float, default=0.5)
    arguments = parser.parse_args()
    device = common.pick_device()
    tokenizer, folder = data.prepare(arguments.data)
    model = load(ROOT / "weights/base.pt", device)[0]
    prompts = common.story_starts(data.tokens(folder, "train"), tokenizer.end, arguments.pairs)
    generator, rng = torch.Generator().manual_seed(0), random.Random(0)
    sides = []
    for _ in range(2):
        tokens, new, parts = [], [], []
        for start in range(0, len(prompts), 250):
            t, n = sampling.sample(model, prompts[start:start + 250].to(device), common.STEPS, tokenizer.end, generator=generator)
            tokens.append(t.cpu())
            new.append(n.cpu())
            parts.append(common.judge(tokenizer, t, n))
            print(f"{start + len(t)} of {len(prompts)}", flush=True)
        sides.append((torch.cat(tokens), torch.cat(new), torch.cat(parts)))
    (ta, na, pa), (tb, nb, pb) = sides
    sa, sb = pa.sum(1), pb.sum(1)
    first = torch.tensor([annotator.prefers_first(a, b, rng, arguments.noise) for a, b in zip(sa.tolist(), sb.tolist())])
    pick = first[:, None]
    pairs = {"chosen": torch.where(pick, ta, tb), "rejected": torch.where(pick, tb, ta), "chosen_new": torch.where(first, na, nb),
             "rejected_new": torch.where(first, nb, na), "chosen_score": torch.where(first, sa, sb), "rejected_score": torch.where(first, sb, sa)}
    (ROOT / "results").mkdir(exist_ok=True)
    torch.save(pairs, ROOT / "results/pairs.pt")
    differ = pairs["chosen_score"] != pairs["rejected_score"]
    right = (pairs["chosen_score"] > pairs["rejected_score"])[differ].float().mean().item()
    both = torch.cat([pa, pb])
    summary = {"pairs": len(first), "noise": arguments.noise, "reader_picked_the_better_one": right, "pairs_with_a_better_one": differ.float().mean().item(),
               "base": dict(zip(("speech", "ending", "variety"), both.mean(0).tolist())), "base_score": both.sum(1).mean().item(),
               "mean_new_tokens": torch.cat([na, nb]).float().mean().item()}
    (ROOT / "results/collection.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(summary)


if __name__ == "__main__":
    main()

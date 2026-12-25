"""Score every tuned model on 500 story openings none of them has seen, using the hidden reader's real rules.

    python3 evaluate.py

Writes results/evaluation.json.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re

import torch

from prefs import common, data, methods, sampling
from prefs.model import load

ROOT = common.ROOT
WORD = re.compile(r"[a-z']+")


def continuations(make, prompts, device, chunk=125, seed=0):
    generator = torch.Generator().manual_seed(seed)
    tokens, new = zip(*(make(prompts[s:s + chunk].to(device), generator) for s in range(0, len(prompts), chunk)))
    return torch.cat(tokens), torch.cat(new)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=pathlib.Path, default=data.DATA)
    parser.add_argument("--prompts", type=int, default=500)
    arguments = parser.parse_args()
    device = common.pick_device()
    tokenizer, folder = data.prepare(arguments.data)
    prompts = common.story_starts(data.tokens(folder, "valid"), tokenizer.end, arguments.prompts)
    base = load(ROOT / "weights/base.pt", device)[0]
    reward_model = None
    if (ROOT / "weights/reward.pt").exists():
        reward_model = methods.RewardModel(base).to(device)
        reward_model.load_state_dict(torch.load(ROOT / "weights/reward.pt", weights_only=True))
        reward_model.eval()
    P, end = common.PROMPT, tokenizer.end
    makers = {"Starting model": (base, lambda p, g: sampling.sample(base, p, common.STEPS, end, generator=g), 125)}
    for path in sorted((ROOT / "weights").glob("*.pt")):
        if path.stem not in ("base", "reward"):
            policy = load(path, device)[0]
            makers[path.stem] = (policy, lambda p, g, policy=policy: sampling.sample(policy, p, common.STEPS, end, generator=g), 125)
    if reward_model is not None:
        for n in (4, 16):
            makers[f"best-of-{n}"] = (None, lambda p, g, n=n: methods.best_of(base, reward_model, p, common.STEPS, end, n, g), 256 // n)
    results, base_score = {}, None
    for name, (policy, make, chunk) in makers.items():
        tokens, new = continuations(make, prompts, device, chunk)
        parts = common.judge(tokenizer, tokens, new)
        score = parts.sum(1)
        base_score = score if base_score is None else base_score
        with torch.no_grad():
            chunks = [slice(s, s + 125) for s in range(0, len(tokens), 125)]
            under_base = torch.cat([sampling.log_probability(base, tokens[c], new[c], P) for c in chunks]).cpu()
            row = {"score": score.mean().item(), **dict(zip(("speech", "ending", "variety"), parts.mean(0).tolist())),
                   "beats_starting_model": ((score > base_score).float() + 0.5 * (score == base_score).float()).mean().item(),
                   "surprise_to_starting_model": (-under_base.sum() / new.sum().cpu()).item(), "new_tokens": new.float().mean().item()}
            if policy is not None:
                own = torch.cat([sampling.log_probability(policy, tokens[c], new[c], P) for c in chunks]).cpu()
                row["drift"] = (own - under_base).mean().item()                          # estimates KL(policy, starting model) per story
            if reward_model is not None:
                row["learned_reward"] = torch.cat([reward_model(tokens[c], new[c], P) for c in chunks]).mean().item()
        texts = [tokenizer.decode(t[P:P + n]) for t, n in zip(tokens.cpu().tolist(), new.cpu().tolist())]
        pairs = [b for text in texts for b in zip(WORD.findall(text.lower()), WORD.findall(text.lower())[1:])]
        row["distinct_pairs"] = len(set(pairs)) / max(1, len(pairs))
        row["samples"] = [{"opening": tokenizer.decode(prompts[i].tolist()), "continuation": texts[i]} for i in range(2)]
        results[name] = row
        print(f"{name}: score {row['score']:.3f} (speech {row['speech']:.2f}, ending {row['ending']:.2f}, variety {row['variety']:.3f}), beats the starting model "
              f"{100 * row['beats_starting_model']:.0f}%, surprise {row['surprise_to_starting_model']:.3f}, drift {row.get('drift', float('nan')):.2f}, "
              f"{row['new_tokens']:.0f} tokens", flush=True)
    (ROOT / "results/evaluation.json").write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    main()

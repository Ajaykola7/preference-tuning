"""Tune the starting model on the comparisons.

    python3 tune.py --method sft
    python3 tune.py --method dpo --beta 0.1
    python3 tune.py --method reward                       the reward model, needed by the next one and by reranking
    python3 tune.py --method reinforce --penalty 0.05
"""

from __future__ import annotations

import argparse
import copy
import json
import pathlib

import torch

from prefs import common, data, methods, sampling
from prefs.model import load, save

ROOT = common.ROOT
HELD_OUT = 500


def batches(count, size, steps, generator):
    for _ in range(steps):
        yield torch.randint(0, count, (size,), generator=generator)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--method", choices=("sft", "dpo", "reward", "reinforce"), required=True)
    parser.add_argument("--beta", type=float, default=0.1, help="DPO: how strongly to hold on to the starting model (larger holds closer)")
    parser.add_argument("--penalty", type=float, default=0.05, help="reinforce: weight of the drift penalty (larger holds closer)")
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--data", type=pathlib.Path, default=data.DATA)
    arguments = parser.parse_args()
    device = common.pick_device()
    tokenizer, _ = data.prepare(arguments.data)
    torch.manual_seed(0)
    generator = torch.Generator().manual_seed(0)
    base = load(ROOT / "weights/base.pt", device)[0]
    for p in base.parameters():
        p.requires_grad_(False)
    pairs = {k: v.to(device) for k, v in torch.load(ROOT / "results/pairs.pt", weights_only=True).items()}
    train = {k: v[:-HELD_OUT] for k, v in pairs.items()}
    held = {k: v[-HELD_OUT:] for k, v in pairs.items()}
    count, P = len(train["chosen"]), common.PROMPT
    name = {"sft": "sft", "dpo": f"dpo-beta{arguments.beta:g}", "reward": "reward", "reinforce": f"reinforce-penalty{arguments.penalty:g}"}[arguments.method]
    steps = arguments.steps or {"sft": 400, "dpo": 600, "reward": 600, "reinforce": 300}[arguments.method]
    learner = (methods.RewardModel(base) if arguments.method == "reward" else copy.deepcopy(base)).to(device)
    for p in learner.parameters():
        p.requires_grad_(True)
    learner.train()
    optimiser = torch.optim.AdamW(learner.parameters(), arguments.lr or {"sft": 1e-4, "dpo": 1e-4, "reward": 1e-4, "reinforce": 3e-5}[arguments.method], weight_decay=0.0)
    reward_model = None
    if arguments.method == "reinforce":
        reward_model = methods.RewardModel(base).to(device)
        reward_model.load_state_dict(torch.load(ROOT / "weights/reward.pt", weights_only=True))
        reward_model.eval()
    history = []
    for step, pick in enumerate(batches(count, arguments.batch, steps, generator)):
        pick = pick.to(device)
        row = {"step": step + 1}
        if arguments.method == "sft":
            loss = -(sampling.log_probability(learner, train["chosen"][pick], train["chosen_new"][pick], P) / train["chosen_new"][pick]).mean()
        elif arguments.method == "dpo":
            with torch.no_grad():
                ref = [sampling.log_probability(base, train[k][pick], train[k + "_new"][pick], P) for k in ("chosen", "rejected")]
            now = [sampling.log_probability(learner, train[k][pick], train[k + "_new"][pick], P) for k in ("chosen", "rejected")]
            loss = methods.dpo_loss(now[0], now[1], ref[0], ref[1], arguments.beta)
        elif arguments.method == "reward":
            loss = methods.comparison_loss(learner(train["chosen"][pick], train["chosen_new"][pick], P), learner(train["rejected"][pick], train["rejected_new"][pick], P))
        else:
            loss, reward, drift = methods.reinforce_loss(learner, base, reward_model, train["chosen"][pick][:, :P], common.STEPS, tokenizer.end, arguments.penalty, generator)
            row.update(learned_reward=reward, drift=drift)
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(learner.parameters(), 1.0)
        optimiser.step()
        row["loss"] = loss.item()
        if (step + 1) % 25 == 0 or step + 1 == steps:
            if arguments.method == "reinforce":                               # for the record only: what readers would say
                learner.eval()
                tokens, new = sampling.sample(learner, held["chosen"][:128, :P], common.STEPS, tokenizer.end, generator=generator)
                with torch.no_grad():
                    row["held_out_learned_reward"] = reward_model(tokens, new, P).mean().item()
                row["true_score"] = common.judge(tokenizer, tokens, new).sum(1).mean().item()
                learner.train()
            history.append(row)
            print("  ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in row.items()), flush=True)
    learner.eval()
    out = {"history": history}
    if arguments.method == "reward":
        with torch.no_grad():
            c, r = learner(held["chosen"], held["chosen_new"], P), learner(held["rejected"], held["rejected_new"], P)
        differ = held["chosen_score"] != held["rejected_score"]
        truth = held["chosen_score"] > held["rejected_score"]
        out["agrees_with_the_reader"] = (c > r).float().mean().item()
        out["agrees_with_the_true_order"] = ((c > r) == truth)[differ].float().mean().item()
        print({k: v for k, v in out.items() if k != "history"})
        torch.save({k: v.cpu() for k, v in learner.state_dict().items()}, ROOT / "weights/reward.pt")
    else:
        save(learner, ROOT / f"weights/{name}.pt", method=arguments.method)
    (ROOT / f"results/tuning_{name}.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()

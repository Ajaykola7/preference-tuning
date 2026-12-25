"""Four ways to use "readers preferred A to B".

sft:     keep training on the preferred continuations only.
dpo:     Direct Preference Optimization (Rafailov et al., 2023): raise the preferred continuation's probability relative
         to the rejected one's, measured against the frozen starting model.
reward:  fit a reward model to the comparisons (Bradley-Terry), then either
         - rerank: sample n continuations and return the one the reward model likes best, or
         - reinforce: train the policy to raise the reward model's score, with a penalty for drifting from the
           starting model (the RLHF recipe, with a plain policy gradient in place of PPO).
"""

from __future__ import annotations

import copy

import torch
from torch import nn
from torch.nn import functional as F

from . import sampling


def dpo_loss(policy_chosen, policy_rejected, reference_chosen, reference_rejected, beta):
    """All four are log-probabilities of whole continuations, (b,). log 2 when the policy is still the reference."""
    return -F.logsigmoid(beta * ((policy_chosen - reference_chosen) - (policy_rejected - reference_rejected))).mean()


class RewardModel(nn.Module):
    """The language model's own layers, read at each row's last new token, with one number as output."""

    def __init__(self, base):
        super().__init__()
        self.body = copy.deepcopy(base)
        self.head = nn.Linear(base.config.width, 1).to(next(base.parameters()).device)        # on the GPU if the base is
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, tokens, new, prompt_length):
        hidden = self.body.features(tokens)[0]
        last = (prompt_length + new - 1).clamp(max=tokens.shape[1] - 1)
        return self.head(self.body.norm(hidden[torch.arange(len(tokens)), last]))[:, 0]


def comparison_loss(reward_chosen, reward_rejected):
    """Bradley-Terry: the chance that A is preferred to B is sigmoid(r(A) - r(B))."""
    return -F.logsigmoid(reward_chosen - reward_rejected).mean()


def reinforce_loss(policy, reference, reward_model, prompts, steps, end, penalty, generator=None):
    """One policy-gradient step's loss. Samples from the policy, scores the samples with the reward model, and
    penalises log(policy / reference) on the same samples: an estimate of penalty * KL(policy, reference).
    Returns (loss, mean reward, mean KL per sequence)."""
    prompt_length = prompts.shape[1]
    policy.eval()
    tokens, new = sampling.sample(policy, prompts, steps, end, generator=generator)
    policy.train()
    with torch.no_grad():
        reward = reward_model(tokens, new, prompt_length)
        ref = sampling.log_probability(reference, tokens, new, prompt_length)
    logp = sampling.log_probability(policy, tokens, new, prompt_length)
    drift = logp - ref
    gain = reward - penalty * drift.detach()
    advantage = gain - gain.mean()
    # d/dtheta E[reward - penalty * log(pi / ref)] = E[(reward - penalty * log(pi / ref)) dlog pi], baseline subtracted
    return -(advantage * logp).mean(), reward.mean().item(), drift.mean().item()


@torch.no_grad()
def best_of(policy, reward_model, prompts, steps, end, n, generator=None):
    """Sample n continuations per prompt and keep the reward model's favourite."""
    b = len(prompts)
    tokens, new = sampling.sample(policy, prompts.repeat_interleave(n, 0), steps, end, generator=generator)
    reward = reward_model(tokens, new, prompts.shape[1]).view(b, n)
    pick = reward.argmax(1) + torch.arange(b, device=prompts.device) * n
    return tokens[pick], new[pick]

import math
import random
import unittest

import numpy as np
import torch

from prefs import annotator, common, methods, sampling
from prefs.model import GPT, Config
from prefs.tokenizer import Tokenizer

SMALL = Config(vocab=12, width=32, layers=2, heads=4, context=48, hidden=48)
END = 11


def model(seed=0):
    torch.manual_seed(seed)
    return GPT(SMALL).eval()


class Reader(unittest.TestCase):
    def test_what_the_reader_likes(self):
        story = 'Tom said, "Let us go home." They walked back and had tea. Then they slept well.'
        self.assertEqual(annotator.parts(story, 60, True), (1.0, 1.0, 1.0))
        self.assertEqual(annotator.parts(story, 20, True)[1], 0.0)                 # too abrupt
        self.assertEqual(annotator.parts(story, 96, False)[1], 0.0)                # ran out of room
        self.assertEqual(annotator.parts("They walked back and had tea.", 60, True)[0], 0.0)
        self.assertEqual(annotator.parts('He said "a".', 60, True)[0], 0.0)        # a quoted letter is not speech
        looping = "the cat sat on the mat and " * 4
        self.assertAlmostEqual(annotator.parts(looping, 60, True)[2], 7 / 26)      # 28 words, 26 triples, 7 different
        self.assertEqual(annotator.parts("", 0, False), (0.0, 0.0, 0.0))

    def test_the_reader_is_noisy(self):
        rng = random.Random(0)
        picks = np.mean([annotator.prefers_first(2.0, 1.5, rng, noise=0.5) for _ in range(20000)])
        self.assertAlmostEqual(picks, 1 / (1 + math.exp(-1)), delta=0.01)
        self.assertTrue(all(annotator.prefers_first(3.0, 0.0, rng, noise=0.01) for _ in range(100)))

    def test_judging_reads_only_the_new_tokens(self):
        tokenizer = Tokenizer([])
        text = 'x' * common.PROMPT + 'Sam said "hello there" and ' + "went home to rest and play again with his friends " * 2
        tokens = torch.tensor([tokenizer.encode(text) + [tokenizer.end] + [tokenizer.end] * 5])
        new = torch.tensor([tokens.shape[1] - common.PROMPT - 5])
        speech, ending, variety = common.judge(tokenizer, tokens, new)[0].tolist()
        self.assertEqual((speech, ending), (1.0, 1.0))
        self.assertLess(variety, 1.0)
        self.assertEqual(common.judge(tokenizer, tokens, new - 1)[0, 1].item(), 0.0)        # no end token within the count

    def test_story_openings(self):
        tokens = np.concatenate([np.full(30, 5), [END], np.arange(40) % 10, [END], np.full(10, 3), [END], np.full(50, 7)]).astype(np.uint16)
        starts = common.story_starts(tokens, END, 5)
        self.assertEqual(starts.shape, (2, common.PROMPT))                           # the 10-token story is too short
        self.assertEqual(starts[1].tolist(), [7] * common.PROMPT)


class Sampling(unittest.TestCase):
    def test_rows_stop_at_the_end_token(self):
        m = model()
        with torch.no_grad():
            m.embed.weight[END] *= 3                                                  # make endings likely
        prompts = torch.randint(0, 10, (64, 5))
        tokens, new = sampling.sample(m, prompts, 20, END, generator=torch.Generator().manual_seed(0))
        self.assertEqual(tokens.shape, (64, 25))
        self.assertTrue(0 < (new < 20).sum() < 64)
        for row, n in zip(tokens.tolist(), new.tolist()):
            added = row[5:]
            self.assertTrue(END not in added[:n - 1])
            self.assertTrue(n == 20 or added[n - 1] == END)
            self.assertTrue(all(t == END for t in added[n:]))
        again, _ = sampling.sample(m, prompts, 20, END, generator=torch.Generator().manual_seed(0))
        self.assertTrue(torch.equal(again, tokens))

    def test_what_comes_after_a_position_does_not_change_its_logits(self):
        m = model()
        tokens = torch.randint(0, 11, (6, 20))
        with torch.no_grad():
            for position in (1, 7, 20):
                grown = m(tokens[:, :position])[0][:, -1]                              # the text so far, and nothing after it
                torch.testing.assert_close(sampling.next_logits(m, tokens, position), grown, atol=1e-5, rtol=0)
            other = tokens.clone()
            other[:, 7:] = (other[:, 7:] + 3) % 11
            torch.testing.assert_close(sampling.next_logits(m, other, 7), sampling.next_logits(m, tokens, 7), atol=1e-5, rtol=0)
            self.assertGreater((sampling.next_logits(m, other, 8) - sampling.next_logits(m, tokens, 8)).abs().max().item(), 1e-3)

    def test_logits_come_from_normalised_features(self):
        m = model()
        tokens = torch.randint(0, 11, (2, 9))
        with torch.no_grad():
            features = m.features(tokens)[0]
            torch.testing.assert_close(m(tokens)[0], m.unembed(features))
            torch.testing.assert_close(m.unembed(400 * features), m.unembed(100 * features), atol=1e-4, rtol=1e-4)    # their size does not matter

    def test_log_probability(self):
        m = model()
        tokens = torch.randint(0, 11, (3, 16))
        new = torch.tensor([4, 11, 1])
        total, each, keep = sampling.log_probability(m, tokens, new, 5, each=True)
        with torch.no_grad():
            logp = m(tokens[:, :-1])[0].log_softmax(-1)
        for i in range(3):
            expected = sum(logp[i, 5 + j - 1, tokens[i, 5 + j]] for j in range(int(new[i])))
            self.assertAlmostEqual(total[i].item(), expected.item(), places=4)
        self.assertEqual(keep.sum(1).tolist(), [4, 11, 1])

    def test_samples_follow_the_model(self):
        m = model()
        prompts = torch.tensor([[1, 2, 3]]).expand(4000, 3)
        tokens, _ = sampling.sample(m, prompts, 1, END, generator=torch.Generator().manual_seed(0))
        with torch.no_grad():
            expected = m(prompts[:1])[0][0, -1].softmax(-1)
        torch.testing.assert_close(torch.bincount(tokens[:, -1], minlength=12) / 4000, expected, atol=0.03, rtol=0)


class Methods(unittest.TestCase):
    def test_dpo_loss(self):
        zero = torch.zeros(4)
        self.assertAlmostEqual(methods.dpo_loss(zero, zero, zero, zero, 0.1).item(), math.log(2), places=6)
        loss = methods.dpo_loss(torch.tensor([-3.0]), torch.tensor([-9.0]), torch.tensor([-5.0]), torch.tensor([-6.0]), 0.5)
        self.assertAlmostEqual(loss.item(), math.log(1 + math.exp(-0.5 * (2 + 3))), places=6)
        chosen, rejected = torch.tensor([-5.0], requires_grad=True), torch.tensor([-6.0], requires_grad=True)
        methods.dpo_loss(chosen, rejected, chosen.detach(), rejected.detach(), 0.1).backward()
        self.assertTrue(chosen.grad.item() < 0 < rejected.grad.item())               # descent raises chosen, lowers rejected

    def test_comparison_loss(self):
        self.assertAlmostEqual(methods.comparison_loss(torch.tensor([2.0]), torch.tensor([0.0])).item(), math.log(1 + math.exp(-2)), places=6)

    def test_reward_model_reads_the_last_new_token(self):
        reward = methods.RewardModel(model())
        with torch.no_grad():
            reward.head.weight.normal_()
        tokens = torch.randint(0, 11, (2, 20))
        new = torch.tensor([6, 15])
        changed = tokens.clone()
        changed[0, 5 + 6:] = 3                                                        # after row 0's last new token
        torch.testing.assert_close(reward(changed, new, 5), reward(tokens, new, 5))
        changed[0, 5 + 5] = (tokens[0, 5 + 5] + 1) % 11                               # its last new token itself
        self.assertNotAlmostEqual(reward(changed, new, 5)[0].item(), reward(tokens, new, 5)[0].item(), places=4)

    @unittest.skipUnless(torch.backends.mps.is_available() or torch.cuda.is_available(), "needs a GPU")
    def test_reward_model_follows_its_base_to_the_gpu(self):
        device = "mps" if torch.backends.mps.is_available() else "cuda"
        reward = methods.RewardModel(model().to(device))
        self.assertEqual(reward.head.weight.device.type, device)
        scores = reward(torch.randint(0, 11, (2, 20), device=device), torch.tensor([6, 15], device=device), 5)
        self.assertEqual((scores.shape, scores.device.type), ((2,), device))

    def test_reward_model_learns_a_taste(self):
        """Readers prefer continuations with more 7s."""
        base, g = model(), torch.Generator().manual_seed(0)
        reward = methods.RewardModel(base)
        optimiser = torch.optim.Adam(reward.parameters(), 3e-3)
        def pairs(n):
            a, b = torch.randint(0, 11, (n, 14), generator=g), torch.randint(0, 11, (n, 14), generator=g)
            more = ((a[:, 4:] == 7).sum(1) >= (b[:, 4:] == 7).sum(1))[:, None]
            return torch.where(more, a, b), torch.where(more, b, a)
        new = torch.full((64,), 10)
        for _ in range(200):
            chosen, rejected = pairs(64)
            loss = methods.comparison_loss(reward(chosen, new, 4), reward(rejected, new, 4))
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
        chosen, rejected = pairs(64)
        differ = (chosen[:, 4:] == 7).sum(1) != (rejected[:, 4:] == 7).sum(1)
        self.assertGreater((reward(chosen, new, 4) > reward(rejected, new, 4))[differ].float().mean(), 0.85)

    def sevens(self, policy, seed=5):
        prompts = torch.randint(0, 10, (256, 4), generator=torch.Generator().manual_seed(seed))
        tokens, new = sampling.sample(policy, prompts, 8, END, generator=torch.Generator().manual_seed(seed))
        return (tokens[:, 4:] == 7).float().mean().item()

    def test_dpo_moves_the_model_towards_the_preferred(self):
        base = model()
        policy = GPT(SMALL)
        policy.load_state_dict(base.state_dict())
        optimiser = torch.optim.Adam(policy.parameters(), 1e-3)
        g = torch.Generator().manual_seed(0)
        for _ in range(120):
            prompts = torch.randint(0, 10, (32, 4), generator=g)
            a, na = sampling.sample(base, prompts, 8, END, generator=g)
            b, nb = sampling.sample(base, prompts, 8, END, generator=g)
            first = ((a[:, 4:] == 7).sum(1) >= (b[:, 4:] == 7).sum(1))
            chosen, rejected = torch.where(first[:, None], a, b), torch.where(first[:, None], b, a)
            cn, rn = torch.where(first, na, nb), torch.where(first, nb, na)
            with torch.no_grad():
                ref = sampling.log_probability(base, chosen, cn, 4), sampling.log_probability(base, rejected, rn, 4)
            loss = methods.dpo_loss(sampling.log_probability(policy, chosen, cn, 4), sampling.log_probability(policy, rejected, rn, 4), ref[0], ref[1], 0.5)
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
        self.assertGreater(self.sevens(policy.eval()), 1.5 * self.sevens(base))

    def test_reinforce_follows_the_reward_and_the_penalty_holds_it_back(self):
        base = model()
        reward = lambda tokens, new, p: (tokens[:, p:] == 7).float().sum(1)             # noqa: E731
        found = {}
        for penalty in (0.0, 5.0):
            policy = GPT(SMALL)
            policy.load_state_dict(base.state_dict())
            optimiser = torch.optim.Adam(policy.parameters(), 1e-3)
            g = torch.Generator().manual_seed(0)
            for _ in range(100):
                loss, _, drift = methods.reinforce_loss(policy, base, reward, torch.randint(0, 10, (64, 4), generator=g), 8, END, penalty, g)
                optimiser.zero_grad()
                loss.backward()
                optimiser.step()
            found[penalty] = (self.sevens(policy.eval()), drift)
        self.assertGreater(found[0.0][0], 2 * self.sevens(base))
        self.assertLess(found[5.0][0], found[0.0][0])
        self.assertLess(found[5.0][1], 0.5 * found[0.0][1])

    def test_reinforce_ignores_a_reward_everyone_gets(self):
        """Adding the same amount to every sample's reward says nothing about which sample was better."""
        base, policy = model(), model(1)
        prompts = torch.randint(0, 10, (32, 4), generator=torch.Generator().manual_seed(0))
        losses = []
        for bonus in (0.0, 100.0):
            reward = lambda tokens, new, p, bonus=bonus: (tokens[:, p:] == 7).float().sum(1) + bonus     # noqa: E731
            loss, mean_reward, _ = methods.reinforce_loss(policy, base, reward, prompts, 8, END, 0.1, torch.Generator().manual_seed(1))
            losses.append((loss.item(), mean_reward))
        self.assertAlmostEqual(losses[0][0], losses[1][0], places=3)
        self.assertAlmostEqual(losses[1][1] - losses[0][1], 100.0, places=3)

    def test_best_of_n_keeps_the_reward_models_favourite(self):
        base = model()
        reward = lambda tokens, new, p: (tokens[:, p:] == 7).float().sum(1)             # noqa: E731
        prompts = torch.randint(0, 10, (64, 4))
        one, _ = methods.best_of(base, reward, prompts, 8, END, 1, torch.Generator().manual_seed(0))
        best, _ = methods.best_of(base, reward, prompts, 8, END, 8, torch.Generator().manual_seed(0))
        self.assertTrue(torch.equal(best[:, :4], prompts))
        self.assertGreater((best[:, 4:] == 7).float().mean(), 2 * (one[:, 4:] == 7).float().mean())


if __name__ == "__main__":
    unittest.main()

# preference-tuning

A language model can be taught what people prefer without anyone writing down the rules: show readers two
continuations, record which one they pick, and learn from the picks. This repository does that end to end at small
scale, with four methods written from scratch in PyTorch on the same comparisons: fine-tuning on the preferred
texts, Direct Preference Optimization (DPO), a learned reward model with a policy gradient (the RLHF recipe), and the
same reward model used only to pick the best of several samples.

The reader here is a program with hidden rules. The models never see the rules, only noisy picks, and because the
rules are known, every tuned model can be scored on what the reader really wants instead of on a learned stand-in.

On 500 story openings no model had seen, the reward model with a policy gradient did best. The reader preferred its
stories to the starting model's 93% of the time, mostly because it learned to finish them (86% of stories, up from 7%).
DPO learned that the reader likes speech but seldom learned endings, and with too little hold on the starting model its
text fell apart. Fine-tuning on the preferred texts barely moved the model; picking the best of 16 samples landed
between the two.

## Results

![Score against drift, the score's three parts, and head-to-head wins for every model](docs/overview.png)

Each model continued the same 500 unseen openings, and its continuations were scored by the reader's real rules. "Beats
the starting model" is the share of openings where its continuation scores higher than the starting model's continuation
of the same opening (ties count half).

| Model | Reader's score (0 to 3) | Someone speaks | Ends properly | Does not repeat | Beats the starting model |
|---|---|---|---|---|---|
| Starting model | 1.63 | 0.57 | 0.07 | 0.984 | 50% |
| Fine-tune on the preferred stories | 1.72 | 0.65 | 0.09 | 0.986 | 55% |
| Reward model picks the best of 4 | 1.93 | 0.80 | 0.14 | 0.986 | 65% |
| Reward model picks the best of 16 | 2.04 | 0.92 | 0.14 | 0.986 | 69% |
| DPO, beta 0.02 | 1.95 | 0.94 | 0.01 | 0.999 | 77% |
| DPO, beta 0.1 | 2.18 | 1.00 | 0.19 | 0.992 | 76% |
| DPO, beta 0.5 | 2.04 | 1.00 | 0.06 | 0.988 | 71% |
| Policy gradient, penalty 0 | 2.88 | 1.00 | 0.92 | 0.960 | 96% |
| Policy gradient, penalty 0.05 | 2.82 | 0.98 | 0.86 | 0.985 | 93% |
| Policy gradient, penalty 0.5 | 2.10 | 0.89 | 0.22 | 0.986 | 71% |

What it cost. *Drift* is the tuned model's log-probability of its own continuations minus the starting model's, averaged
over the 500: an estimate of the KL divergence from the starting model, in nats per story (best of n has no model of its
own to measure). The *starting model's loss* is its average negative log-probability per token on the text; it rises
when a model writes what the starting model would not. *Distinct word pairs* is the share of adjacent word pairs, over
all 500 continuations, that are not repeats of an earlier one. *Learned reward* is the reward model's average score.

| Model | Drift (nats per story) | Starting model's loss on the text | Distinct word pairs | Length (tokens) | Learned reward |
|---|---|---|---|---|---|
| Starting model | 0 | 1.70 | 0.43 | 95 | -0.42 |
| Fine-tune on the preferred stories | 7.0 | 1.67 | 0.44 | 94 | 0.25 |
| Reward model picks the best of 4 | n/a | 1.66 | 0.44 | 94 | 3.03 |
| Reward model picks the best of 16 | n/a | 1.62 | 0.43 | 95 | 4.85 |
| DPO, beta 0.02 | 425 | 6.27 | 0.82 | 95 | 1.51 |
| DPO, beta 0.1 | 43.6 | 2.25 | 0.51 | 93 | 2.87 |
| DPO, beta 0.5 | 16.9 | 1.84 | 0.46 | 95 | 2.25 |
| Policy gradient, penalty 0 | 47.6 | 1.89 | 0.28 | 65 | 5.31 |
| Policy gradient, penalty 0.05 | 15.5 | 1.47 | 0.38 | 71 | 4.58 |
| Policy gradient, penalty 0.5 | 2.5 | 1.61 | 0.44 | 92 | 2.40 |

- **The policy gradient won by learning to end stories.** At penalty 0.05, endings rose from 7% to 86% and stories got
  shorter (95 to 71 tokens). It is the only method that writes during training and has its own text scored. The others
  learn only from the starting model's stories, and only 7% of those end properly. That is the likely reason, not tested
  here.
- **The drift penalty buys variety for almost nothing.** Without it the score is a little higher (2.88 against 2.82),
  but the drift triples (47.6 against 15.5), repeats rise and distinct word pairs fall from 0.38 to 0.28: the stories
  narrow towards a pattern (sample below). A penalty of 0.5 held the model so close (drift 2.5) that it gained far less
  (2.10). Even at 0.05 the text is *more* typical of the starting model than the starting model's own samples are (loss
  1.47 against 1.70). The policy gradient narrows the writing as well as improving it.
- **DPO learned speech, not endings, and with a small beta its text fell apart.** All three settings put speech in
  nearly every story (0.94 to 1.00), but endings stayed between 1% and 19%. A larger beta held the model closer (drift
  425, 44 and 17 for beta 0.02, 0.1 and 0.5). At beta 0.02 the text is no longer English (sample below), yet it still
  beat the starting model 77% of the time: nonsense with quote marks passes two of the reader's three rules.
- **Fine-tuning on the preferred stories barely moved the model** (1.63 to 1.72). It learns from the winners alone and
  throws away the difference between winner and loser, which is what DPO and the reward model learn from.
- **Best of n gains without training the language model, at n times the cost of writing**: 1.93 with 4 samples and 2.04
  with 16.
- **The learned reward is only a rough stand-in for the reader.** On the 500 held-out comparisons the reward model put
  the better continuation first 70% of the time (where the two differ), close to the 71% at which the noisy reader's own
  picks did so across all 6,500. Across methods it misleads: best of 16 got a higher learned reward than the policy
  gradient at penalty 0.05 (4.85 against 4.58) but a much lower score from the reader (2.04 against 2.82). Taking the
  highest of 16 learned rewards also selects the reward model's mistakes; that is a likely reason, not tested here.

Continuations of the first evaluation opening (it was not chosen for this), "Once upon a time, in a warm and sunny
place, there was a big pit. A little boy named Tom":

- **Starting model**, which runs out of room mid-sentence:
  > found a small, ignorant dog named Max. Max was scared and needed help to fix go to the pit. He knew he had to start
  > the pit first. [...] Everyone clapped and cheered for him. Tom was
- **Policy gradient, penalty 0.05**, which ends the story:
  > found a small, ignorant dog named Max. Max said, "Hi, I am Max." Tom said, "Hi Max! I am Tom. Do you want to play
  > in the pit?" Max barked and wagged his tail. Tom and Max played in the pit all day. They had fun. *(end of story)*
- **Policy gradient, penalty 0**, which also ends, on the greeting pattern its other saved sample uses too:
  > found a small, ignorant dog. Tom said, "Hi, dog. I like your yard." Sam said, "Hi, I and I like your dog too. Let's
  > be friends and have fun together." Tom and Sam became friends. They played in the sun and had fun. *(end of story)*
- **DPO, beta 0.02**:
  > found a dirty baseball. and Ibox can walk. Tom's I creat seedcks. [...] buttonts and instinct and
  > turns....................."......

On the laptop's GPU (Apple M3 Pro), the starting model took 37 minutes, each policy-gradient run about 35, each DPO run
about 6, the reward model 4 and fine-tuning 1. All the scoring in `evaluate.py` took 23 minutes.

## How it works

1. **The starting model** ([`train_base.py`](train_base.py)) is a 5.8 million parameter GPT trained on TinyStories
   with its own byte-pair tokenizer of 4,096 tokens. It writes short children's stories and knows nothing of the
   reader.
2. **The reader** ([`prefs/annotator.py`](prefs/annotator.py)) gives a continuation one point each for someone
   speaking, for bringing the story to an end (not in the first 40 tokens, and not by running out of room), and for
   not repeating itself. Shown two continuations it picks the better one with a probability that grows with the
   difference, so close calls are near coin flips.
3. **The comparisons** ([`collect.py`](collect.py)): 6,500 story openings, two continuations of up to 96 tokens each
   from the starting model, and the reader's pick. 500 are kept aside to test the reward model.
4. **Four ways to use them** ([`prefs/methods.py`](prefs/methods.py), [`tune.py`](tune.py)):
   - *Fine-tune on the preferred texts.* Ordinary training on the winners; the losers are thrown away.
   - *DPO* (Rafailov et al., 2023). Raise the winner's probability relative to the loser's, both measured against
     the frozen starting model. No reward model and no sampling during training.
   - *Reward model + policy gradient.* First fit a model that gives each text a number such that winners score
     higher (Bradley-Terry). Then let the language model write, score what it wrote, and make high-scoring text more
     likely, with a penalty for drifting from the starting model. This is the RLHF recipe with a plain policy
     gradient in place of PPO.
   - *Best of n.* Leave the language model alone: sample n continuations and return the one the reward model likes
     best. It costs n times as much at use, and nothing to train beyond the reward model.
5. **Scoring** ([`evaluate.py`](evaluate.py)): 500 story openings no method has seen. Each model's continuations are
   scored by the reader's real rules, compared head to head with the starting model's, and checked for how unlikely
   the starting model finds them, which rises when a model drifts into text the starting model would not write.

## Limits

- **The reader is a rule, not people.** Real preferences are less consistent and far harder to learn; what carries
  over is the mechanics and the trade-offs, not the numbers.
- **The rules are crude.** Nonsense with quote marks passes two of the three, which DPO at beta 0.02 found.
- **A very small model** on a narrow kind of text.
- **Each method was run once**, with one seed, and with settings chosen by a few trials, not a search.
- **A plain policy gradient**, not PPO: no value function and no clipped updates.

## Run it

Python 3.9 or later.

```bash
pip install -r requirements.txt
python3 -m unittest discover -s tests -t .
```

The tests need no data. For the rest, download `TinyStoriesV2-GPT4-train.txt` and `TinyStoriesV2-GPT4-valid.txt` from
[TinyStories on Hugging Face](https://huggingface.co/datasets/roneneldan/TinyStories) (about 2.2 GB) into
`../datasets/tinystories/download`.

```bash
python3 train_base.py                        # the starting model
python3 collect.py                           # the comparisons
python3 tune.py --method sft
python3 tune.py --method dpo --beta 0.1      # the tables also have 0.02 and 0.5
python3 tune.py --method reward              # the reward model, needed by the next line and by best of n
python3 tune.py --method reinforce --penalty 0.05   # the tables also have 0 and 0.5
python3 evaluate.py
python3 scripts/plot.py
```

## Tests

18 tests: what the reader likes, and how noisy its picks are; scoring only the new tokens; story openings; sampled
rows stopping at the end token; the next token's logits not depending on anything after it, and coming from
normalised features; the probability a model gives a continuation, checked by hand; samples following the model's
probabilities; the DPO loss; the comparison loss; the reward model reading the last new token, learning a simple
taste, and sitting on the GPU with its base (skipped where there is no GPU); DPO moving a model towards the
preferred texts; the policy gradient following the reward, held back by the penalty, and unmoved by a reward every
sample gets; and best of n keeping the reward model's favourite.

## Where the numbers come from

Every number in this README comes from running the code in this repository.

## License

MIT, see [LICENSE](LICENSE). TinyStories is by Eldan and Li (2023) and is not included. DPO is from Rafailov et al.
(2023); the reward-model approach follows Christiano et al. (2017) and Ouyang et al. (2022).

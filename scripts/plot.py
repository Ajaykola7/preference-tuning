"""The figure in the README, from results/evaluation.json.

    python3 scripts/plot.py        (after evaluate.py)
"""

import argparse
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
FAMILIES = {"Starting": ("#5f6368", "Starting model"), "sft": ("#188038", "Fine-tune on the preferred stories"),
            "best-of": ("#f29900", "Reward model picks the best of n samples"), "dpo": ("#1a73e8", "DPO"),
            "reinforce": ("#d93025", "Reward model + policy gradient")}
PREFIX = {"dpo": "dpo-beta", "reinforce": "reinforce-penalty", "best-of": "best-of-"}
LABEL_AT = {"reinforce-penalty0.05": (7, -11), "best-of-16": (7, -11), "best-of-4": (7, -4), "dpo-beta0.1": (-8, 5)}   # where a label would hit a neighbour


def family(name):
    return next(k for k in FAMILIES if name.startswith(k))


def setting(name):
    """The number a run was made with (beta, penalty or n), so runs of one method sort by it."""
    key = family(name)
    return float(name[len(PREFIX[key]):]) if key in PREFIX else 0.0


def short(name):
    if name.startswith("dpo-beta"):
        return f"DPO, beta {name[8:]}"
    if name.startswith("reinforce-penalty"):
        return f"policy gradient,\npenalty {name[17:]}"
    return {"sft": "fine-tune on\npreferred", "Starting model": "starting\nmodel"}.get(name, name.replace("best-of-", "best of "))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=pathlib.Path, default=ROOT / "results/evaluation.json")
    parser.add_argument("--out", type=pathlib.Path, default=ROOT / "docs/overview.png")
    arguments = parser.parse_args()
    results = json.loads(arguments.results.read_text())
    names = sorted(results, key=lambda n: (list(FAMILIES).index(family(n)), setting(n)))
    figure, (trade, parts, wins) = plt.subplots(1, 3, figsize=(17.5, 5.8), gridspec_kw={"width_ratios": [1.15, 1.2, 1]})

    surprise = {n: results[n]["surprise_to_starting_model"] for n in names}
    xs = sorted(surprise.values())
    right = xs[-1] + 0.05 * (xs[-1] - xs[0])
    if len(xs) > 2 and xs[-1] - xs[-2] > 2 * (xs[-2] - xs[0]):                  # one run far off to the right: draw it at the edge
        right = xs[-2] + 0.3 * (xs[-2] - xs[0])
    left = xs[0] - 0.08 * (right - xs[0])
    shown = {n: min(surprise[n], right) for n in names}
    for key in ("dpo", "reinforce"):                                              # one line per method, in the order of its setting
        runs = [n for n in names if n.startswith(key)]
        if len(runs) > 1:
            trade.plot([shown[n] for n in runs], [results[n]["score"] for n in runs], "-", color=FAMILIES[key][0], lw=1.2, alpha=0.5)
    for n in names:
        colour = FAMILIES[family(n)][0]
        clipped = surprise[n] > right
        trade.plot(shown[n], results[n]["score"], ">" if clipped else "o", ms=9 if clipped else 8, color=colour, clip_on=False)
        text = short(n).replace("\n", " ")
        if clipped:
            trade.annotate(f"{text}: {surprise[n]:.2f}, off the scale", (shown[n], results[n]["score"]), textcoords="offset points",
                           xytext=(-10, 9), fontsize=7.5, ha="right")
        else:
            dx, dy = LABEL_AT.get(n, (7, 4))
            trade.annotate(text, (shown[n], results[n]["score"]), textcoords="offset points", xytext=(dx, dy), fontsize=7.5,
                           ha="left" if dx > 0 else "right")
    trade.set_xlim(left, right)
    trade.set_xlabel("how unlikely the starting model finds the text (its loss per token)")
    trade.set_ylabel("the hidden reader's score (0 to 3)")
    trade.set_title("What the reader gains, and how far the text moves")

    x, bottom = np.arange(len(names)), np.zeros(len(names))
    for part, colour, label in (("speech", "#8ab4f8", "someone speaks"), ("ending", "#1a73e8", "the story ends properly"), ("variety", "#174ea6", "does not repeat itself")):
        values = np.array([results[n][part] for n in names])
        parts.bar(x, values, bottom=bottom, color=colour, label=label)
        bottom += values
    parts.set_ylim(0, 3.75)
    parts.set_yticks([0, 0.5, 1, 1.5, 2, 2.5, 3])
    parts.set_xticks(x)
    parts.set_xticklabels([short(n) for n in names], fontsize=7.5, rotation=40, ha="right")
    parts.set_ylabel("the reader's score, part by part (each 0 to 1)")
    parts.set_title("What the reader's score is made of")
    parts.legend(frameon=False, fontsize=8.5, loc="upper left", ncol=2)

    wins.barh(x, [100 * results[n]["beats_starting_model"] for n in names], color=[FAMILIES[family(n)][0] for n in names])
    wins.axvline(50, color="#5f6368", lw=0.8, ls="--")
    wins.set_yticks(x)
    wins.set_yticklabels([short(n).replace("\n", " ") for n in names], fontsize=8)
    wins.invert_yaxis()
    wins.set_xlim(0, 100)
    wins.set_xlabel("stories the reader prefers to the starting model's (%)")
    wins.set_title("Head to head with the starting model")
    for axis in (trade, parts, wins):
        axis.grid(alpha=0.25)
        axis.spines[["top", "right"]].set_visible(False)
    keys = [k for k in FAMILIES if any(family(n) == k for n in names)]
    figure.legend([Line2D([], [], marker="o", ls="", ms=8, color=FAMILIES[k][0]) for k in keys], [FAMILIES[k][1] for k in keys],
                  loc="upper center", ncol=len(keys), frameon=False, fontsize=9.5)
    figure.tight_layout(rect=(0, 0, 1, 0.93))
    arguments.out.parent.mkdir(exist_ok=True)
    figure.savefig(arguments.out, dpi=125, metadata={"Software": None})


if __name__ == "__main__":
    main()

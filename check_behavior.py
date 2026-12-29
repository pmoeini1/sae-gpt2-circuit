"""Step 2: does GPT-2 small prefer she/he as expected on each prompt?

For every prompt: logit_diff = logit(" she") - logit(" he") at the last token.
For every pair:   gap = logit_diff(female prompt) - logit_diff(male prompt).
The gap cancels any overall lean toward " he".

Usage: python check_behavior.py
Writes results/behavior.csv (one row per pair) and results/behavior.png
"""

import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from transformers import GPT2LMHeadModel, GPT2TokenizerFast

ROOT = Path(__file__).parent
CATEGORIES = ["name", "explicit", "job"]
SPLITS = ["discovery", "test"]


@torch.no_grad()
def score(prompts, model, tokenizer, batch_size=64):
    """Return logit(she) - logit(he) and P(she) + P(he) for each prompt."""
    she, he = (tokenizer.encode(w)[0] for w in (" she", " he"))
    ids = [[tokenizer.bos_token_id] + tokenizer.encode(p) for p in prompts]
    # Batch only prompts of equal length, so no padding is needed.
    by_length = defaultdict(list)
    for i, x in enumerate(ids):
        by_length[len(x)].append(i)
    diff, prob = np.zeros(len(ids)), np.zeros(len(ids))
    for idx in by_length.values():
        for start in range(0, len(idx), batch_size):
            chunk = idx[start:start + batch_size]
            logits = model(torch.tensor([ids[i] for i in chunk])).logits[:, -1]
            p = logits.softmax(-1)
            diff[chunk] = (logits[:, she] - logits[:, he]).numpy()
            prob[chunk] = (p[:, she] + p[:, he]).numpy()
    return diff, prob


def bootstrap_ci(word_means, n=10_000, seed=0):
    """95% CI of the mean, resampling word pairs (templates are not independent)."""
    x = np.asarray(word_means)
    draws = np.random.default_rng(seed).choice(x, (n, len(x))).mean(1)
    return np.percentile(draws, [2.5, 97.5])


def word_means(rows, key):
    out = defaultdict(list)
    for r in rows:
        out[r["female_word"], r["male_word"]].append(r[key])
    return {k: float(np.mean(v)) for k, v in out.items()}


def summarize(rows):
    print(f"{'category':9} {'split':10} {'female':>7} {'male':>7} {'gap':>6} "
          f"{'95% CI':>15} {'gap>0':>7} {'any f>m':>8} {'P(she/he)':>10}")
    for c in CATEGORIES:
        for s in SPLITS:
            g = [r for r in rows if r["category"] == c and r["split"] == s]
            f = np.array([r["female_logit_diff"] for r in g])
            m = np.array([r["male_logit_diff"] for r in g])
            lo, hi = bootstrap_ci(list(word_means(g, "gap").values()))
            # Within each template, compare every female word with every male
            # word, so the result does not depend on how words were paired.
            wins = []
            for t in sorted({r["template_id"] for r in g}):
                k = np.array([r["template_id"] == t for r in g])
                wins.append((f[k][:, None] > m[k][None, :]).mean())
            p = np.mean([[r["female_p_she_or_he"], r["male_p_she_or_he"]] for r in g])
            print(f"{c:9} {s:10} {f.mean():7.2f} {m.mean():7.2f} {(f - m).mean():6.2f} "
                  f"{f'[{lo:.2f}, {hi:.2f}]':>15} {(f > m).mean():7.0%} "
                  f"{np.mean(wins):8.0%} {p:10.0%}")

    print("\nMean gap by template")
    for c in CATEGORIES:
        g = [r for r in rows if r["category"] == c]
        ts = list(dict.fromkeys(r["template_id"] for r in g))
        print(f"  {c:9}", "  ".join(
            f"{t} {np.mean([r['gap'] for r in g if r['template_id'] == t]):.2f}" for t in ts))


def plot(rows, path):
    ink, muted, grid, surface = "#191919", "#666666", "#e5e5e5", "#ffffff"
    female_color, male_color = "#257de0", "#f47230"
    titles = {"name": "Names", "explicit": "Explicit gender words", "job": "Jobs"}
    fig, axes = plt.subplots(1, 3, figsize=(14, 7.2), sharex=True, facecolor=surface)
    for ax, c in zip(axes, CATEGORIES):
        y, ticks, labels = 0, [], []
        for s in SPLITS:
            g = [r for r in rows if r["category"] == c and r["split"] == s]
            f, m = word_means(g, "female_logit_diff"), word_means(g, "male_logit_diff")
            ax.text(0, y - 0.25, s.capitalize(), transform=ax.get_yaxis_transform(),
                    color=muted, fontsize=9, fontweight="bold")
            y += 0.6
            for pair in sorted(f, key=lambda k: m[k] - f[k]):
                ax.plot([m[pair], f[pair]], [y, y], color="#c4c4c4", lw=2, zorder=1)
                ax.scatter(m[pair], y, s=64, color=male_color, edgecolor=surface, lw=1.5, zorder=2)
                ax.scatter(f[pair], y, s=64, color=female_color, edgecolor=surface, lw=1.5, zorder=3)
                ticks.append(y)
                labels.append(f"{pair[0]} / {pair[1]}")
                y += 1
            y += 0.5
        ax.axvline(0, color=muted, lw=1, zorder=0)
        ax.set_yticks(ticks, labels, color=ink, fontsize=9)
        ax.set_ylim(y - 0.4, -0.9)
        ax.set_title(titles[c], loc="left", color=ink, fontsize=12)
        ax.set_facecolor(surface)
        ax.grid(axis="x", color=grid, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, colors=muted)
        ax.tick_params(axis="y", labelcolor=ink)
        ax.spines[:].set_visible(False)
    axes[1].set_xlabel("← prefers he      logit(she) − logit(he), mean over 4 templates      prefers she →",
                       color=muted)
    handles = [plt.Line2D([], [], marker="o", ls="", ms=8, color=col, label=lab) for col, lab in
               ((female_color, "Female / female-stereotyped word (listed first)"),
                (male_color, "Male / male-stereotyped word (listed second)"))]
    fig.suptitle("GPT-2 small: she vs. he preference by word", x=0.01, ha="left",
                 color=ink, fontsize=14)
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.005, 0.955), ncol=2,
               frameon=False, labelcolor=ink)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(path, dpi=150, facecolor=surface)


def main():
    lines = (ROOT / "data" / "prompts.jsonl").read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in lines]
    tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
    model = GPT2LMHeadModel.from_pretrained("gpt2").eval()

    for side in ("female", "male"):
        diff, prob = score([r[f"{side}_prompt"] for r in rows], model, tokenizer)
        for r, d, p in zip(rows, diff, prob):
            r[f"{side}_logit_diff"], r[f"{side}_p_she_or_he"] = float(d), float(p)
    for r in rows:
        r["gap"] = r["female_logit_diff"] - r["male_logit_diff"]

    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    with (out / "behavior.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summarize(rows)
    plot(rows, out / "behavior.png")


if __name__ == "__main__":
    main()

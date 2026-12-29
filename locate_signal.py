"""Step 4: at which layers and tokens does the gender signal sit?

For each pair, copy the residual stream from one prompt into the other at one
layer and one token position, then finish the forward pass. "Swapped" is the
share of the she/he gap that follows the copied activation, averaged over both
directions: 0% = no effect, 100% = the prompt now behaves like its partner.

Layer L is the input to block L; layer 12 is the output of the last block.
"job (re-paired)" repeats jobs with female and male words matched differently,
because the original job pairing is arbitrary.

Usage: python locate_signal.py
Writes results/locate_signal.csv and results/locate_signal.png
"""

import os
os.environ.setdefault("USE_TF", "0")  # skip transformers' slow TensorFlow import

import csv
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from transformers import GPT2LMHeadModel, GPT2TokenizerFast

ROOT = Path(__file__).parent
GROUPS = ["name", "explicit", "job", "job (re-paired)"]
SPLITS = ["discovery", "test"]
POSITIONS = ["subject", "next", "between", "final"]
N_LAYERS = 12
WORKERS, THREADS = 3, 3  # prompts are short, so a few small workers beat one big one


def repaired_jobs(rows, shifts=(1, 2, 3)):
    """Job prompts with each female word matched to other male words."""
    by_template = defaultdict(list)
    for r in rows:
        if r["category"] == "job":
            by_template[r["template_id"]].append(r)
    return [{**f, "category": "job (re-paired)", "male_word": m["male_word"],
             "male_prompt": m["male_prompt"]}
            for g in by_template.values() for s in shifts
            for f, m in zip(g, g[s:] + g[:s])]


def run_blocks(model, h, start=0):
    """Residual stream at the input of each block from `start`, plus the final output."""
    states = [h]
    for block in model.transformer.h[start:]:
        out = block(states[-1])
        states.append(out[0] if isinstance(out, tuple) else out)
    return states


def position_masks(batch, n_tokens):
    """Boolean (n_pairs, n_tokens) mask per position. Tokens include BOS at 0."""
    t = torch.arange(n_tokens)
    subject = torch.tensor([r["subject_pos"] + 1 for r in batch])[:, None]
    final = n_tokens - 1
    return {
        "subject": t == subject,
        "next": (t == subject + 1) & (t < final),   # the verb: said, went, was, ...
        "between": (t > subject + 1) & (t < final),  # anything after that; can be empty
        "final": (t == final).expand(len(batch), -1),
    }


@torch.no_grad()
def swap_effects(rows, model, tokenizer):
    """Return gap (n_pairs,) and effect (n_pairs, layers, positions) in logits.

    Effect is NaN where a prompt has no token in that position.
    """
    she, he = (tokenizer.encode(w)[0] for w in (" she", " he"))
    direction = model.lm_head.weight[she] - model.lm_head.weight[he]

    def logit_diff(h):
        return model.transformer.ln_f(h[:, -1]) @ direction

    gap = np.zeros(len(rows))
    effect = np.full((len(rows), N_LAYERS + 1, len(POSITIONS)), np.nan)
    by_length = defaultdict(list)
    for i, r in enumerate(rows):
        by_length[r["n_tokens"]].append(i)

    for idx in by_length.values():
        batch, n = [rows[i] for i in idx], len(idx)
        # First half female prompts, second half their male partners.
        ids = torch.tensor([[tokenizer.bos_token_id] + tokenizer.encode(r[f"{side}_prompt"])
                            for side in ("female", "male") for r in batch])
        embed = model.transformer.wte(ids) + model.transformer.wpe(torch.arange(ids.shape[1]))
        states = run_blocks(model, embed)
        clean = logit_diff(states[-1])
        reference = model(ids).logits[:, -1]
        assert torch.allclose(clean, reference[:, she] - reference[:, he], atol=1e-3)
        gap[idx] = (clean[:n] - clean[n:]).numpy()

        for p, mask in enumerate(position_masks(batch, ids.shape[1]).values()):
            present = mask.any(1).numpy()
            if not present.any():
                continue
            mask = mask.repeat(2, 1)[..., None]
            for layer, h in enumerate(states):
                partner = h.roll(n, 0)
                patched = run_blocks(model, torch.where(mask, partner, h), layer)[-1]
                change = clean - logit_diff(patched)
                # Female prompts should drop and male prompts should rise.
                both = ((change[:n] - change[n:]) / 2).numpy()
                effect[np.array(idx)[present], layer, p] = both[present]
    return gap, effect


def plot(results, path):
    ink, muted, grid, surface = "#191919", "#666666", "#e5e5e5", "#ffffff"
    colors = {"name": "#257de0", "explicit": "#f47230", "job": "#00b894"}
    labels = {"name": "Names", "explicit": "Explicit gender words", "job": "Jobs"}
    titles = {"subject": "Subject word", "next": "Next token (the verb)",
              "between": "Tokens in between", "final": "Final token"}
    fig, axes = plt.subplots(1, 4, figsize=(14, 4.6), sharey=True, facecolor=surface)
    for ax, position in zip(axes, POSITIONS):
        for c, color in colors.items():
            for split, style in zip(SPLITS, ("-", (0, (2, 1.5)))):
                y = [100 * r["swapped"] for r in results if r["group"] == c
                     and r["split"] == split and r["position"] == position]
                ax.plot(range(N_LAYERS + 1), y, color=color, lw=2, ls=style)
        ax.set_title(titles[position], loc="left", color=ink, fontsize=11)
        ax.set_xticks(range(0, 13, 2))
        ax.set_ylim(-8, 106)
        ax.yaxis.set_major_formatter("{x:.0f}%")
        ax.set_facecolor(surface)
        ax.grid(color=grid, lw=0.8)
        ax.tick_params(length=0, colors=muted)
        ax.spines[:].set_visible(False)
    axes[0].set_ylabel("Share of she/he gap swapped", color=muted)
    fig.supxlabel("Layer (input to that block; 12 = final output)", color=muted, fontsize=10)
    handles = [plt.Line2D([], [], color=colors[c], lw=2, label=labels[c]) for c in colors]
    handles += [plt.Line2D([], [], color=muted, lw=2, ls=s, label=l)
                for s, l in (("-", "Discovery"), ((0, (2, 1.5)), "Test"))]
    fig.suptitle("Where the gender signal sits in GPT-2 small", x=0.01, ha="left",
                 color=ink, fontsize=14)
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.005, 0.93), ncol=5,
               frameon=False, labelcolor=ink)
    fig.tight_layout(rect=(0, 0, 1, 0.87))
    fig.savefig(path, dpi=150, facecolor=surface)


def load():
    tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
    return GPT2LMHeadModel.from_pretrained("gpt2").eval(), tokenizer


def init_worker():
    global worker_model
    torch.set_num_threads(THREADS)
    worker_model = load()


def run_chunk(rows):
    return swap_effects(rows, *worker_model)


def swap_effects_parallel(rows, chunk_size=24):
    """swap_effects, split into independent chunks of equal-length prompts."""
    order = sorted(range(len(rows)), key=lambda i: rows[i]["n_tokens"])
    chunks = []
    for i in order:
        if (not chunks or len(chunks[-1]) == chunk_size
                or rows[chunks[-1][0]]["n_tokens"] != rows[i]["n_tokens"]):
            chunks.append([])
        chunks[-1].append(i)
    gap = np.zeros(len(rows))
    effect = np.full((len(rows), N_LAYERS + 1, len(POSITIONS)), np.nan)
    with ProcessPoolExecutor(WORKERS, initializer=init_worker) as pool:
        for idx, (g, e) in zip(chunks, pool.map(run_chunk, [[rows[i] for i in c] for c in chunks])):
            gap[idx], effect[idx] = g, e
    return gap, effect


def main():
    lines = (ROOT / "data" / "prompts.jsonl").read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in lines]
    rows += repaired_jobs(rows)
    gap, effect = swap_effects_parallel(rows)

    results = []
    for g in GROUPS:
        for s in SPLITS:
            k = np.array([r["category"] == g and r["split"] == s for r in rows])
            for p, position in enumerate(POSITIONS):
                has = k & ~np.isnan(effect[:, 0, p])
                for layer in range(N_LAYERS + 1):
                    results.append({
                        "group": g, "split": s, "position": position, "layer": layer,
                        "n_pairs": int(has.sum()),
                        # Ratio of means, so pairs with tiny gaps cannot dominate.
                        "swapped": effect[has, layer, p].mean() / gap[has].mean(),
                    })

    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    with (out / "locate_signal.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    plot(results, out / "locate_signal.png")

    for position in POSITIONS:
        print(f"\n{position}: share of gap swapped, by layer")
        print(f"  {'':26}" + "".join(f"{l:>5}" for l in range(N_LAYERS + 1)))
        for g in GROUPS:
            for s in SPLITS:
                y = [r["swapped"] for r in results if r["group"] == g
                     and r["split"] == s and r["position"] == position]
                print(f"  {g + ' ' + s:26}" + "".join(f"{100 * v:5.0f}" for v in y))


if __name__ == "__main__":
    main()

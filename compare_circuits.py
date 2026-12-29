"""Step 8: do names, explicit words and jobs use the same latents, and from where on?

Each category gets its own latents, chosen without looking at the others:
  - the 20 latents shortlisted at each site on its discovery prompts (step 5)
  - on the subject word, also the 5 most active latents of each of its words.
    Test words are new, so their word-specific latents cannot be on a shortlist.
    These are picked by activation only, never by effect.
Latents traced in step 6 are not added, since they were shared by construction.

Overlap      share of category B's attribution that sits on latents A also has.
Cross-test   on B's test prompts, swap A's latents and compare the effect with
             swapping B's own. 100% = A's latents work as well as B's own.

New words    on the subject word, latents built from discovery words only, tested on
             test words. If a category's latents fail even on its own new words,
             "separate" there means separate words, not separate categories.

Bars, fixed before running: shared if at least 80%, separate if at most 20%.

Usage: python compare_circuits.py
Writes results/overlap.csv, results/cross_test.csv and results/cross_test.png
"""

import os
os.environ.setdefault("USE_TF", "0")  # skip transformers' slow TensorFlow import

import csv
import json
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LinearSegmentedColormap

from find_nodes import CATEGORIES, make_groups, slots, write_csv
from locate_signal import ROOT, load, repaired_jobs
from saes import LAYERS, SAE
from validate_circuits import subject_activity

STAGES = {  # stage: (SAE layer, positions swapped together)
    "Layer 3, subject": (3, ("subject",)),
    "Layer 8, subject": (8, ("subject",)),
    "Layer 8, later tokens": (8, ("next", "between", "final")),
    "Layer 11, final": (11, ("final",)),
}
OWN, DRAWS = 5, 2
SHARED, SEPARATE = 0.8, 0.2


def category_latents(activity, rows):
    """{variant: {category: {(layer, position): set of latents}}} and attributions."""
    shortlist = {c: defaultdict(set) for c in CATEGORIES}
    attribution = {}
    with (ROOT / "results" / "nodes.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            site = int(r["layer"]), r["position"]
            shortlist[r["category"]][site].add(int(r["latent"]))
            attribution[r["category"], site, int(r["latent"])] = abs(float(r["discovery_attribution"]))
    full = {c: {site: set(ids) for site, ids in sites.items()} for c, sites in shortlist.items()}
    for r in rows:
        for word in (r["female_word"], r["male_word"]):
            for layer in (3, 8):
                full[r["category"]][layer, "subject"] |= set(
                    activity[layer, word].topk(OWN).indices.tolist())
    return {"full": full, "shortlist": shortlist}, attribution


def overlap_rows(circuits, attribution):
    out = []
    for stage, (layer, positions) in STAGES.items():
        sets = {c: {(p, i) for p in positions for i in circuits["shortlist"][c][layer, p]}
                for c in CATEGORIES}
        for a in CATEGORIES:
            for b in CATEGORIES:
                weight = {(p, i): attribution[b, (layer, p), i] for p, i in sets[b]}
                both = sets[a] & sets[b]
                out.append({"stage": stage, "source": a, "target": b, "shared_latents": len(both),
                            "jaccard": len(both) / len(sets[a] | sets[b]),
                            "weighted_overlap": sum(weight[x] for x in both) / sum(weight.values())})
    return out


def stage_change(g, sae, positions):
    """Partner minus own latents (2n, tokens, 24576) from the stage's first token on."""
    first = g.subject + (0 if positions == ("subject",) else 1)
    if positions == ("final",):
        first = g.n_tokens - 1
    last = first + 1 if positions == ("subject",) else g.n_tokens
    z = sae.encode(g.states[sae.layer][:, first:last])
    where = {p: [s - first for s in slots(p, g.subject, g.n_tokens)] for p in positions}
    return first, z.roll(g.n, 0) - z, where


def matched_random(sites, size, banned, rng):
    """Random latents matched to those in `sites` that differ on the target prompts."""
    out = {}
    for p, ids in sites.items():
        total = size[p]
        free = np.array([i for i in np.flatnonzero(total > 0) if i not in banned])
        logs, taken, picks = np.log(total[free]), np.zeros(len(free), bool), set()
        for i in sorted(ids):
            if total[i] > 0 and not taken.all():
                distance = np.where(taken, np.inf, np.abs(logs - np.log(total[i])))
                nearest = np.argsort(distance)[:min(10, (~taken).sum())]
                pick = rng.choice(nearest)
                taken[pick] = True
                picks.add(int(free[pick]))
        out[p] = picks
    return out


def cross_effects(groups, saes, circuits, rng):
    """{(stage, set name): (n, ) movement in logits} for one target category."""
    out, gap, words = defaultdict(list), [], []
    for g in groups:
        gap.append(g.gap)
        words += [r["female_word"] for r in g.rows]
    for stage, (layer, positions) in STAGES.items():
        sae = saes[layer]
        changes = [stage_change(g, sae, positions) for g in groups]
        size = {p: sum((dz[:, where[p]].abs().sum((0, 1)) for _, dz, where in changes)).numpy()
                for p in positions}
        sets = {}
        for variant, by_category in circuits.items():
            if variant != "full" and positions != ("subject",):
                continue  # identical to "full" away from the subject
            for c in CATEGORIES:
                sets[variant, c] = {p: by_category[c][layer, p] for p in positions}
        banned = set().union(*(ids for s in sets.values() for ids in s.values()))
        if rng is not None:
            for c in CATEGORIES:
                for d in range(DRAWS):
                    sets[f"random{d}", c] = matched_random(sets["full", c], size, banned, rng)
        for g, (first, dz, where) in zip(groups, changes):
            deltas = [dz @ sae.W_dec]
            for s in sets.values():
                ids = sorted(set().union(*s.values()))
                mask = torch.zeros(dz.shape[1], len(ids))
                for p, members in s.items():
                    for t in where[p]:
                        mask[t] = torch.tensor([float(i in members) for i in ids])
                deltas.append((dz[:, :, ids] * mask) @ sae.W_dec[ids])
            everyone = torch.arange(2 * g.n).repeat(len(deltas))
            change = g.change_from(layer, first, everyone, torch.cat(deltas)).split(2 * g.n)
            for name, x in zip([("all latents", "")] + list(sets), change):
                out[(stage, *name)].append(g.pair_effect(x).numpy())
    return {k: np.concatenate(v) for k, v in out.items()}, np.concatenate(gap), np.array(words)


def ratio(top, bottom, words, n=4000, seed=0):
    """sum(top) / sum(bottom) with a 95% CI over word pairs; NaN if bottom may be 0."""
    names = np.unique(words)
    a = np.array([top[words == w].sum() for w in names])
    b = np.array([bottom[words == w].sum() for w in names])
    draw = np.random.default_rng(seed).integers(len(names), size=(n, len(names)))
    lower, upper = np.percentile(b[draw].sum(1), [2.5, 97.5])
    if lower <= 0 <= upper:
        return (float("nan"),) * 3
    return a.sum() / b.sum(), *np.percentile(a[draw].sum(1) / b[draw].sum(1), [2.5, 97.5])


def plot(results, path):
    ink, muted, surface = "#191919", "#666666", "#ffffff"
    cmap = LinearSegmentedColormap.from_list("blue", ["#f3f7fd", "#257de0"])
    names = {"name": "Names", "explicit": "Explicit", "job": "Jobs"}
    look = {(r["stage"], r["source"], r["target"]): r for r in results if r["variant"] == "full"}
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.7), facecolor=surface)
    for ax, stage in zip(axes, STAGES):
        grid = np.array([[look[stage, a, b]["relative"] for b in CATEGORIES] for a in CATEGORIES])
        ax.imshow(np.clip(grid, 0, 1), cmap=cmap, vmin=0, vmax=1)
        for i, a in enumerate(CATEGORIES):
            for j, b in enumerate(CATEGORIES):
                color = "white" if grid[i, j] > 0.6 else ink
                r = look[stage, a, b]
                ax.text(j, i - 0.08, "–" if np.isnan(grid[i, j]) else f"{abs(grid[i, j]) if abs(grid[i, j]) < 0.005 else grid[i, j]:.0%}",
                        ha="center", va="center", color=color, fontsize=14)
                ax.text(j, i + 0.27, f"{abs(r['share']) if abs(r['share']) < 0.005 else r['share']:.0%} of gap",
                        ha="center", va="center",
                        color=color, fontsize=8)
        ax.set_xticks(range(3), names.values(), color=ink)
        ax.set_yticks(range(3), names.values() if ax is axes[0] else [""] * 3, color=ink)
        ax.set_xticks(np.arange(-0.5, 3), minor=True)
        ax.set_yticks(np.arange(-0.5, 3), minor=True)
        ax.grid(which="minor", color=surface, lw=3)
        ax.tick_params(which="both", length=0)
        ax.spines[:].set_visible(False)
        ax.set_title(stage, loc="left", color=ink, fontsize=11)
    axes[0].set_ylabel("Latents chosen from", color=muted)
    fig.supxlabel("Tested on", color=muted, fontsize=10)
    fig.suptitle("Do one category's latents work on another? "
                 "(100% = as well as that category's own latents)",
                 x=0.01, ha="left", color=ink, fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=150, facecolor=surface)


def main():
    lines = (ROOT / "data" / "prompts.jsonl").read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in lines]
    model, tokenizer = load()
    model.requires_grad_(False)
    saes = {layer: SAE(layer) for layer in LAYERS}
    test = [r for r in rows if r["split"] == "test"]
    test_groups = make_groups(test, model, tokenizer)
    others = make_groups([r for r in rows if r["split"] == "discovery"], model, tokenizer)
    activity = subject_activity(test_groups + others, saes)
    circuits, attribution = category_latents(activity, rows)
    circuits["new words"] = category_latents(
        activity, [r for r in rows if r["split"] == "discovery"])[0]["full"]

    overlap = overlap_rows(circuits, attribution)
    rng = np.random.default_rng(0)
    results = []
    targets = [(c, [g for g in test_groups if g.rows[0]["category"] == c], rng) for c in CATEGORIES]
    targets.append(("job (re-paired)", make_groups(repaired_jobs(test), model, tokenizer), None))
    for target, groups, r in targets:
        effect, gap, words = cross_effects(groups, saes, circuits, r)
        for (stage, variant, source), e in effect.items():
            share, lo, hi = ratio(e, gap, words)
            row = {"stage": stage, "variant": variant, "source": source, "target": target,
                   "share": share, "share_low": lo, "share_high": hi}
            own = effect.get((stage, variant if variant == "shortlist" else "full", target.split()[0]))
            row["relative"], row["relative_low"], row["relative_high"] = ratio(e, own, words)
            v = row["relative"]
            row["verdict"] = ("" if np.isnan(v) else "shared" if v >= SHARED
                              else "separate" if v <= SEPARATE else "partial")
            results.append(row)

    write_csv(ROOT / "results" / "overlap.csv", overlap)
    write_csv(ROOT / "results" / "cross_test.csv", results)
    plot(results, ROOT / "results" / "cross_test.png")

    look = {(r["stage"], r["variant"], r["source"], r["target"]): r for r in results}
    pairs = [(a, b) for b in CATEGORIES for a in CATEGORIES if a != b]
    for stage in STAGES:
        print(f"\n{stage}")
        for c in CATEGORIES:
            print(f"  {c:9} own {look[stage, 'full', c, c]['share']:4.0%} of gap, "
                  f"all latents {look[stage, 'all latents', '', c]['share']:4.0%}, "
                  f"{sum(len(circuits['full'][c][STAGES[stage][0], p]) for p in STAGES[stage][1])} latents")
        for a, b in pairs:
            r = look[stage, "full", a, b]
            o = next(x for x in overlap if (x["stage"], x["source"], x["target"]) == (stage, a, b))
            random = [look[stage, f"random{d}", a, b]["relative"] for d in range(DRAWS)]
            extra = ""
            if (stage, "shortlist", a, b) in look:
                extra += f"  shortlist only {look[stage, 'shortlist', a, b]['share']:.0%} of gap"
            if b == "job":
                extra += f"  re-paired {look[stage, 'full', a, 'job (re-paired)']['relative']:.0%}"
            print(f"  {a:>8} -> {b:8} {r['relative']:5.0%} [{r['relative_low']:4.0%},{r['relative_high']:5.0%}] "
                  f"{r['verdict']:8} random {' '.join(f'{x:.0%}' for x in random):9} "
                  f"overlap {o['shared_latents']:2} latents, weighted {o['weighted_overlap']:4.0%}{extra}")
        if (stage, "new words", "name", "name") in look:
            print("  new words, share of gap (rows: latents from)")
            for a in CATEGORIES:
                print(f"    {a:9}" + "".join(
                    f"{b:>10} {r['share']:4.0%} [{r['share_low']:4.0%},{r['share_high']:4.0%}]"
                    for b in CATEGORIES for r in [look[stage, "new words", a, b]]))


if __name__ == "__main__":
    main()

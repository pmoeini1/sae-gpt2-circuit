"""Step 6: which latents feed which, and which attention heads carry the signal?

Edge strength = share of the later latent's female-male difference that follows
when only the earlier latent is swapped with its value in the paired prompt.

  word -> layer 8 / 11   Swap each word's own layer 3 latent (its most active one).
                         Control: swap in another word of the SAME gender group.
  layer 8 -> layer 11    Swap one step 5 latent.
                         Control: 3 latents matched on size of difference.
  mediation              Swap at layer 3, but hold the layer 8 latents at their
                         original values. A drop means the effect ran through them.
  heads                  Split each target latent's input into the direct
                         contributions of every head, then swap the top heads.

An edge is confirmed if, on test prompts, its 95% CI (over word pairs) excludes 0,
it beats its controls, and its sign matches discovery.

Usage: python find_edges.py
Writes results/edges.csv, edges_by_pair.csv, heads.csv, circuits.png
"""

import os
os.environ.setdefault("USE_TF", "0")  # skip transformers' slow TensorFlow import

import json
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from find_nodes import CATEGORIES, latents_at, make_groups, slots, write_csv
from locate_signal import ROOT, load, run_blocks
from saes import LAYERS, SAE

# Latents that moved at least 1% of the gap in step 5 and work across words.
MIDDLE = [(8, "subject", 18206), (8, "subject", 11952), (8, "subject", 15707),
          (8, "next", 600), (8, "next", 15707), (8, "between", 600), (8, "final", 600)]
LATE = [(11, "final", i) for i in (4077, 23772, 14652, 16213, 837)]
TARGETS = MIDDLE + LATE + ["logit"]
HEAD_TARGETS = [(8, "next", 600), (8, "next", 15707), (11, "final", 4077)]
DRAWS, TOP_HEADS = 3, 3


def label(node):
    return node if isinstance(node, str) else f"L{node[0]} {node[1]} {node[2]}"


def activation(sae, x, latent):
    x = x - x.mean(-1, keepdim=True)
    return torch.relu((x - sae.b_dec) @ sae.W_enc[:, latent] + sae.b_enc[latent])


def read_targets(g, saes, states, start):
    """Every target's value (2n, targets), given states from layer `start` on."""
    out = torch.full((2 * g.n, len(TARGETS)), float("nan"))
    for j, t in enumerate(TARGETS[:-1]):
        s = slots(t[1], g.subject, g.n_tokens)
        if s and t[0] >= start:
            out[:, j] = activation(saes[t[0]], states[t[0] - start][:, s], t[2]).sum(1)
    out[:, -1] = g.logit_diff(states[-1])
    return out


def word_latents(groups, sae):
    """The most active layer 3 latent on each word, averaged over its prompts."""
    total = {}
    for g in groups:
        _, z, _ = latents_at(g, sae, "subject")
        words = [r[f"{side}_word"] for side in ("female", "male") for r in g.rows]
        for w, a in zip(words, z[:, 0]):
            total[w] = total.get(w, 0) + a
    return {w: int(a.argmax()) for w, a in total.items()}


def word_swap(g, sae, own, donors):
    """Residual change from giving prompt i the word latent of prompt donors[i]."""
    _, z, _ = latents_at(g, sae, "subject")
    words = [r[f"{side}_word"] for side in ("female", "male") for r in g.rows]
    delta = torch.zeros(2 * g.n, 768)
    for i, j in enumerate(donors):
        for latent in {own[words[i]], own[words[j]]}:
            delta[i] += (z[j, 0, latent] - z[i, 0, latent]) * sae.W_dec[latent]
    return delta


def same_gender_donors(g):
    """For each prompt, the next word of the same gender group in the same template."""
    donors = []
    for offset in (0, g.n):
        for i, r in enumerate(g.rows):
            peers = [k for k, q in enumerate(g.rows) if q["template_id"] == r["template_id"]]
            donors.append(offset + peers[(peers.index(i) + 1) % len(peers)])
    return donors


def matched_controls(groups, sae, rng):
    """{category: DRAWS lists of latents}, each matched one-to-one to MIDDLE."""
    out = {}
    for c in CATEGORIES:
        draws = [[] for _ in range(DRAWS)]
        for layer, position, latent in MIDDLE:
            size = sum(latents_at(g, sae, position)[2].abs().sum((0, 1)) for g in groups
                       if g.rows[0]["category"] == c and slots(position, g.subject, g.n_tokens))
            size = size.numpy()
            used = {n[2] for n in MIDDLE} | {d[2] for draw in draws for d in draw}
            free = [i for i in np.flatnonzero(size > 0) if i not in used]
            target = max(size[latent], size[free].min())
            nearest = sorted(free, key=lambda i: abs(np.log(size[i] / target)))[:10]
            for draw, pick in zip(draws, rng.choice(nearest, DRAWS, replace=False)):
                draw.append((layer, position, int(pick)))
        out[c] = draws
    return out


def hold(g, sae, h, nodes):
    """Reset the given layer 8 latents in h to their original values."""
    h = h.clone()
    for _, position, latent in nodes:
        s = slots(position, g.subject, g.n_tokens)
        if s:
            change = activation(sae, g.states[8][:, s], latent) - activation(sae, h[:, s], latent)
            h[:, s] += change[..., None] * sae.W_dec[latent]
    return h


@torch.no_grad()
def edge_effects(g, saes, own, controls):
    """{source: movement of every target toward the partner's value (n, targets)}."""
    clean = read_targets(g, saes, g.states, 0)
    out = {}

    def record(name, states, start):
        out[name] = g.pair_effect(read_targets(g, saes, states, start) - clean).numpy()

    # From layer 3.
    s, _, dz = latents_at(g, saes[3], "subject")
    x = g.states[3][:, s[0]]
    partners = torch.arange(2 * g.n).roll(g.n).tolist()
    swaps = {"everything": x.roll(g.n, 0) - x, "all latents": dz[:, 0] @ saes[3].W_dec,
             "word": word_swap(g, saes[3], own, partners),
             "word control": word_swap(g, saes[3], own, same_gender_donors(g))}
    h = g.states[3].repeat(len(swaps), 1, 1)
    h[:, s[0]] += torch.cat(list(swaps.values()))
    from_3 = run_blocks(g.model, h, 3)
    stacked = {}  # layer 8 inputs, run together below
    for i, name in enumerate(swaps):
        states = [x[i * 2 * g.n:(i + 1) * 2 * g.n] for x in from_3]
        record(name, states, 3)
        if name in ("everything", "word"):
            for held, nodes in [("middle", MIDDLE)] + [(f"control{d}", c) for d, c in enumerate(controls)]:
                stacked[f"{name} | hold {held}"] = hold(g, saes[8], states[5], nodes)

    # From layer 8: one latent at a time.
    sources = [(label(n), n) for n in MIDDLE]
    sources += [(f"{label(n)} control{d}", c[i]) for d, c in enumerate(controls)
                for i, n in enumerate(MIDDLE)]
    sources = [(name, n, slots(n[1], g.subject, g.n_tokens)) for name, n in sources]
    for name, (_, _, latent), s in sources:
        if not s:
            continue
        z = activation(saes[8], g.states[8][:, s], latent)
        h = g.states[8].clone()
        h[:, s] += (z.roll(g.n, 0) - z)[..., None] * saes[8].W_dec[latent]
        stacked[name] = h
    states = run_blocks(g.model, torch.cat(list(stacked.values())), 8)
    for i, name in enumerate(stacked):
        k = slice(i * 2 * g.n, (i + 1) * 2 * g.n)
        record(name, [h[k] for h in states], 8)
    return (clean[:g.n] - clean[g.n:]).numpy(), out


@torch.no_grad()
def head_outputs(g, position):
    """What each head writes at a token (2n, 12, 12, 768), and its attention to the subject."""
    p = slots(position, g.subject, g.n_tokens)[0]
    out, attention = torch.zeros(2 * g.n, 12, 12, 768), torch.zeros(2 * g.n, 12, 12)
    for l, block in enumerate(g.model.transformer.h):
        q, k, v = (t.unflatten(-1, (12, 64)).transpose(1, 2)
                   for t in block.attn.c_attn(block.ln_1(g.states[l])).split(768, -1))
        weights = (q[:, :, p, None] @ k[:, :, :p + 1].transpose(-1, -2) / 8).softmax(-1)
        z = (weights @ v[:, :, :p + 1])[:, :, 0]
        W = block.attn.c_proj.weight.unflatten(0, (12, 64))
        out[:, l] = torch.einsum("nhd,hdm->nhm", z, W)
        attention[:, l] = weights[:, :, 0, g.subject]
    return p, out, attention


@torch.no_grad()
def head_contributions(g, sae, target):
    """Direct share-able contribution of each head to a latent's input: (n, 12, 12)."""
    layer, position, latent = target
    p, out, attention = head_outputs(g, position)
    direction = sae.W_enc[:, latent] - sae.W_enc[:, latent].mean()
    write = out[:, :layer] @ direction
    x = g.states[layer][:, p] @ direction
    return ((write[:g.n] - write[g.n:]).numpy(), (x[:g.n] - x[g.n:]).numpy(),
            attention[:, :layer].numpy().reshape(2, g.n, layer, 12).mean(0))


@torch.no_grad()
def head_swap(g, saes, target, heads):
    """Swap these heads' outputs at the target's token; return target and logit movement."""
    p, out, _ = head_outputs(g, target[1])
    delta = out.roll(g.n, 0) - out
    first = min(l for l, _ in heads)  # earlier blocks are unchanged
    h = g.states[first]
    for l in range(first, 12):
        if l == target[0]:
            at_target = h
        h = run_one(g.model, h, l)
        for head in [b for a, b in heads if a == l]:
            h = h.clone()
            h[:, p] += delta[:, l, head]
    sae = saes[target[0]]
    moved = (activation(sae, at_target[:, p], target[2])
             - activation(sae, g.states[target[0]][:, p], target[2]))
    return g.pair_effect(torch.stack([moved, g.logit_diff(h) - g.clean], 1)).numpy()


def run_one(model, h, layer):
    out = model.transformer.h[layer](h)
    return out[0] if isinstance(out, tuple) else out


def ratio_ci(effect, total, words, n=4000, seed=0):
    """sum(effect) / sum(total) with a 95% CI over word pairs; NaN if total may be 0."""
    has = ~np.isnan(effect) & ~np.isnan(total)
    if not total[has].any():
        return (float("nan"),) * 3
    names = np.unique(words[has])
    e = np.array([effect[has & (words == w)].sum() for w in names])
    t = np.array([total[has & (words == w)].sum() for w in names])
    draw = np.random.default_rng(seed).integers(len(names), size=(n, len(names)))
    boot_t = t[draw].sum(1)
    lo, hi = np.percentile(boot_t, [2.5, 97.5])
    if lo <= 0 <= hi:
        return (float("nan"),) * 3
    return e.sum() / t.sum(), *np.percentile(e[draw].sum(1) / boot_t, [2.5, 97.5])


def draw_circuits(edges, path):
    ink, muted, line, surface = "#191919", "#666666", "#257de0", "#ffffff"
    names = {"name": "Names", "explicit": "Explicit gender words", "job": "Jobs"}
    boxes = {"word": (0, 3, "Word's own\nlatent")}
    for i, n in enumerate(MIDDLE):
        boxes[label(n)] = (1, 6 - i, f"{n[2]}\n{'verb' if n[1] == 'next' else n[1]}")
    for i, n in enumerate(LATE):
        boxes[label(n)] = (2, 5.4 - 1.2 * i, str(n[2]))
    boxes["logit"] = (3, 3, "she / he")
    fig, axes = plt.subplots(1, 3, figsize=(16, 6.6), facecolor=surface)
    for ax, c in zip(axes, CATEGORIES):
        shown = [e for e in edges if e["category"] == c and e["split"] == "test"
                 and e["confirmed"] and abs(e["share"]) >= 0.02
                 and e["source"] in boxes and e["target"] in boxes
                 and boxes[e["target"]][0] - boxes[e["source"]][0] == 1]
        used = {e["source"] for e in shown} | {e["target"] for e in shown}
        for e in shown:
            (x0, y0, _), (x1, y1, _) = boxes[e["source"]], boxes[e["target"]]
            ax.plot([x0, x1], [y0, y1], color=line, lw=1 + 10 * min(abs(e["share"]), 0.6),
                    alpha=0.55, solid_capstyle="round", zorder=1)
        for key, (x, y, text) in boxes.items():
            on = key in used
            ax.text(x, y, text, ha="center", va="center", fontsize=9, zorder=2,
                    color=ink if on else "#a0a0a0",
                    bbox=dict(boxstyle="round,pad=0.35", fc=surface, ec=ink if on else "#d0d0d0"))
        for x, t in enumerate(["Layer 3", "Layer 8", "Layer 11", "Output"]):
            ax.text(x, 6.8, t, ha="center", color=muted, fontsize=9)
        ax.set_title(names[c], loc="left", color=ink, fontsize=12)
        ax.set(xlim=(-0.45, 3.4), ylim=(-0.6, 7.1))
        ax.axis("off")
    fig.suptitle("Confirmed connections of at least 2% (thicker = stronger; gray = none found)",
                 x=0.01, ha="left", color=ink, fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=140, facecolor=surface)


def main():
    lines = (ROOT / "data" / "prompts.jsonl").read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in lines]
    model, tokenizer = load()
    model.requires_grad_(False)
    saes = {layer: SAE(layer) for layer in LAYERS}
    groups = make_groups([r for r in rows if r["split"] == "discovery"], model, tokenizer)
    tests = make_groups([r for r in rows if r["split"] == "test"], model, tokenizer)
    own = word_latents(groups + tests, saes[3])
    controls = matched_controls(tests, saes[8], np.random.default_rng(0))

    # Collect per-pair movements: data[split, category][source] = list of (n, targets).
    data = defaultdict(lambda: defaultdict(list))
    for split, gs in (("discovery", groups), ("test", tests)):
        for g in gs:
            c = g.rows[0]["category"]
            total, effects = edge_effects(g, saes, own, controls[c] if split == "test" else [])
            bucket = data[split, c]
            bucket["_rows"] += g.rows
            bucket["_total"].append(total)
            for name in effects.keys() | {k for k in bucket if k[0] != "_"}:
                missing = np.full((g.n, len(TARGETS)), np.nan)
                while len(bucket[name]) < len(bucket["_total"]) - 1:  # absent in earlier groups
                    bucket[name].append(np.full_like(bucket["_total"][len(bucket[name])], np.nan))
                bucket[name].append(effects.get(name, missing))

    edges, by_pair = [], []
    for (split, c), bucket in data.items():
        rows_, total = bucket.pop("_rows"), np.concatenate(bucket.pop("_total"))
        words = np.array([r["female_word"] for r in rows_])
        merged = {k: np.concatenate(v) for k, v in bucket.items()}
        for source, e in merged.items():
            for j, target in enumerate(TARGETS):
                if np.isnan(e[:, j]).all():
                    continue
                share, lo, hi = ratio_ci(e[:, j], total[:, j], words)
                edges.append({"source": source, "target": label(target), "category": c,
                              "split": split, "share": share, "ci_low": lo, "ci_high": hi})
        for i, r in enumerate(rows_):
            by_pair.append({"pair_id": r["pair_id"], "split": split,
                            "female_latent": own[r["female_word"]], "male_latent": own[r["male_word"]],
                            **{f"difference in {label(t)}": total[i, j] for j, t in enumerate(TARGETS)},
                            **{f"word -> {label(t)}": merged["word"][i, j]
                               for j, t in enumerate(TARGETS)}})

    lookup = {(e["source"], e["target"], e["category"], e["split"]): e for e in edges}
    middle = {label(n) for n in MIDDLE}
    for e in edges:
        e["largest_control"], e["confirmed"] = None, None
        if e["split"] != "test" or e["source"] not in middle | {"word"}:
            continue
        if e["source"] in middle and e["target"] in middle:
            continue  # same layer: overlap between latents, not a connection
        names = (["word control"] if e["source"] == "word"
                 else [f"{e['source']} control{d}" for d in range(DRAWS)])
        limit = np.nanmax([abs(lookup[n, e["target"], e["category"], "test"]["share"]) for n in names]
                          + [0])
        found = lookup.get((e["source"], e["target"], e["category"], "discovery"))
        e["largest_control"] = limit
        e["confirmed"] = bool(found and e["ci_low"] * e["ci_high"] > 0 and abs(e["share"]) > limit
                              and e["share"] * found["share"] > 0)

    heads = []
    print("Heads (share of the latent's input difference written directly)")
    for target in HEAD_TARGETS:
        parts = defaultdict(list)
        for split, gs in (("discovery", groups), ("test", tests)):
            for g in gs:
                parts[split, g.rows[0]["category"]].append(head_contributions(g, saes[target[0]], target))
        share, attention = {}, {}
        for key, v in parts.items():
            write, x, a = (np.concatenate(t) for t in zip(*v))
            share[key], attention[key] = write.sum(0) / x.sum(), a.mean(0)
        mean = np.mean([share["discovery", c] for c in CATEGORIES], 0)
        # Only heads that run between this SAE layer and the previous one.
        first = {8: 3, 11: 8}[target[0]]
        order = [(l, h) for l, h in zip(*np.unravel_index(np.argsort(-mean, None), mean.shape))
                 if l >= first]
        top = [(int(l), int(h)) for l, h in order[:TOP_HEADS]]
        rest = [(l, h) for l in range(first, target[0]) for h in range(12) if (l, h) not in top]
        for (split, c), s in share.items():
            for l in range(first, target[0]):
                for h in range(12):
                    heads.append({"target": label(target), "category": c, "split": split,
                                  "head": f"{l}.{h}", "direct_share": s[l, h],
                                  "attention_to_subject": attention[split, c][l, h],
                                  "top": (l, h) in top})
        for c in CATEGORIES:
            gs = [g for g in tests if g.rows[0]["category"] == c]
            words = np.array([r["female_word"] for g in gs for r in g.rows])
            j = TARGETS.index(target)
            total = np.concatenate([np.stack([
                (lambda v: (v[:g.n] - v[g.n:]).numpy())(read_targets(g, saes, g.states, 0)[:, k])
                for k in (j, -1)], 1) for g in gs])
            cells = []
            for name, chosen in (("top", top), ("other heads", rest)):
                e = np.concatenate([head_swap(g, saes, target, chosen) for g in gs])
                for k, what in enumerate((label(target), "logit")):
                    v = ratio_ci(e[:, k], total[:, k], words)
                    edges.append({"source": f"heads for {label(target)}: "
                                            + (" ".join(f"{a}.{b}" for a, b in top) if name == "top" else name),
                                  "target": what, "category": c, "split": "test", "share": v[0],
                                  "ci_low": v[1], "ci_high": v[2],
                                  "largest_control": None, "confirmed": None})
                    cells.append(f"{name}->{'latent' if k == 0 else 'logit'} {v[0]:.0%}")
            direct = "  ".join(f"{l}.{h} {share['test', c][l, h]:.0%} (att {attention['test', c][l, h]:.2f})"
                               for l, h in top)
            print(f"  {label(target):18}{c:9} direct: {direct}   swap: {'  '.join(cells)}")

    show = lambda e: "   n/a" if e is None or np.isnan(e["share"]) else (
        f"{e['share']:5.0%}" + ("*" if e["confirmed"] else " "))
    short = [label(t).replace("subject", "sub").replace("between", "btw").replace("final", "fin")
             for t in TARGETS]
    print("\nEdges on test prompts (* confirmed)")
    for c in CATEGORIES:
        print(f"\n{c:28}" + "".join(f"{t[-12:]:>13}" for t in short))
        for source in ["everything", "all latents", "word", "word control",
                       "everything | hold middle", "word | hold middle"] + [label(n) for n in MIDDLE]:
            print(f"  {source:26}" + "".join(
                f"{show(lookup.get((source, label(t), c, 'test'))):>13}" for t in TARGETS))
        for source in ("everything", "word"):
            v = [[lookup[f"{source} | hold control{d}", label(t), c, "test"]["share"]
                  for d in range(DRAWS)] for t in LATE + ["logit"]]
            print(f"  {source + ' | hold controls':26}" + " " * 13 * len(MIDDLE)
                  + "".join(f"{np.mean(x):12.0%} " for x in v))

    out = ROOT / "results"
    write_csv(out / "edges.csv", edges)
    write_csv(out / "edges_by_pair.csv", by_pair)
    write_csv(out / "heads.csv", heads)
    # Output edges come from step 5's single-latent swaps on the same test prompts.
    import csv
    with (out / "nodes.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            node = f"L{r['layer']} {r['position']} {r['latent']}"
            if r["layer"] == "11" and node in {label(n) for n in LATE}:
                edges.append({"source": node, "target": "logit", "category": r["category"],
                              "split": "test", "share": float(r["test_effect"]),
                              "confirmed": r["confirmed"] == "True"})
    draw_circuits(edges, out / "circuits.png")


if __name__ == "__main__":
    main()

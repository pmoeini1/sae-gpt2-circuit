"""Step 5: which SAE latents carry the she/he gap, for names, explicit words, jobs?

1. Shortlist (discovery prompts only): attribution patching estimates how much of
   the gap would follow if one latent took its value from the paired prompt.
2. Confirm (test prompts only): actually make that swap, one latent at a time.
   The SAE's error is left in place, so only the latent changes.

Effects are shares of the she/he gap, as in step 4.

Usage: python find_nodes.py
Writes results/nodes.csv (one row per shortlisted latent) and results/node_sets.csv
"""

import os
os.environ.setdefault("USE_TF", "0")  # skip transformers' slow TensorFlow import

import csv
import json
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F

from locate_signal import ROOT, load, repaired_jobs, run_blocks
from saes import LAYERS, SAE

CATEGORIES = ["name", "explicit", "job"]
# Where step 4 found the signal at each SAE layer.
SITES = [(3, "subject"), (8, "subject"), (8, "next"), (8, "between"), (8, "final"),
         (11, "final")]
SHORTLIST, CONTROLS, BATCH = 20, 20, 256
SETS = ["everything", "all latents", "SAE error", "shortlist", "controls"]


def slots(position, subject, n_tokens):
    """Token indices of a position (BOS is token 0). Can be empty."""
    final = n_tokens - 1
    return {"subject": [subject], "next": [subject + 1] if subject + 1 < final else [],
            "between": list(range(subject + 2, final)), "final": [final]}[position]


class Group:
    """Prompt pairs with the same token layout: females first, then their partners."""

    def __init__(self, index, rows, model, tokenizer):
        self.index, self.rows, self.n = np.array(index), rows, len(rows)
        self.model = model
        self.subject, self.n_tokens = rows[0]["subject_pos"] + 1, rows[0]["n_tokens"] + 1
        she, he = (tokenizer.encode(w)[0] for w in (" she", " he"))
        self.direction = (model.lm_head.weight[she] - model.lm_head.weight[he]).detach()
        ids = torch.tensor([[tokenizer.bos_token_id] + tokenizer.encode(r[f"{side}_prompt"])
                            for side in ("female", "male") for r in rows])
        with torch.no_grad():
            embed = model.transformer.wte(ids) + model.transformer.wpe(torch.arange(ids.shape[1]))
            self.states = run_blocks(model, embed)
            self.clean = self.logit_diff(self.states[-1])
        self.gap = (self.clean[:self.n] - self.clean[self.n:]).numpy()

    def logit_diff(self, h):
        return self.model.transformer.ln_f(h[:, -1]) @ self.direction

    def pair_effect(self, change):
        """Per-prompt logit changes (2n, ...) -> movement toward the partner (n, ...)."""
        return (change[self.n:] - change[:self.n]) / 2

    def gradient(self, layer):
        h = self.states[layer].clone().requires_grad_()
        self.logit_diff(run_blocks(self.model, h, layer)[-1]).sum().backward()
        return h.grad

    @torch.no_grad()
    def change_from(self, layer, first, prompt, delta):
        """Logit change when delta (m, k, 768) is added at tokens first..first+k-1.

        prompt (m,) says which prompt each row edits. Tokens before `first` cannot
        be affected, so only later tokens are recomputed.
        """
        out = torch.zeros(len(prompt))
        for i in range(0, len(prompt), BATCH):
            p, d = prompt[i:i + BATCH], delta[i:i + BATCH]
            h = self.states[layer][p, first:].clone()
            h[:, :d.shape[1]] += d
            total = self.n_tokens
            mask = torch.ones(total, total, dtype=torch.bool).tril()[first:]
            for l in range(layer, len(self.model.transformer.h)):
                block = self.model.transformer.h[l]
                context = torch.cat([self.states[l][p, :first], h], 1)
                q, k, v = (t.unflatten(-1, (12, 64)).transpose(1, 2)
                           for t in block.attn.c_attn(block.ln_1(context)).split(768, -1))
                a = F.scaled_dot_product_attention(q[:, :, first:], k, v, attn_mask=mask)
                h = h + block.attn.c_proj(a.transpose(1, 2).flatten(2))
                h = h + block.mlp(block.ln_2(h))
            out[i:i + BATCH] = self.logit_diff(h) - self.clean[p]
        return out


def make_groups(rows, model, tokenizer):
    by_layout = defaultdict(list)
    for i, r in enumerate(rows):
        by_layout[r["category"], r["subject_pos"], r["n_tokens"]].append(i)
    return [Group(idx, [rows[i] for i in idx], model, tokenizer) for idx in by_layout.values()]


def latents_at(group, sae, position):
    """Latents (2n, k, 24576) at a position, and partner minus own."""
    s = slots(position, group.subject, group.n_tokens)
    z = sae.encode(group.states[sae.layer][:, s])
    return s, z, z.roll(group.n, 0) - z


def shortlist(groups, saes):
    """Top latents by |attribution|: {(site, category): [(latent, share of gap), ...]}."""
    total = defaultdict(lambda: torch.zeros(saes[LAYERS[0]].W_dec.shape[0]))
    gap = defaultdict(float)
    for g in groups:
        category = g.rows[0]["category"].split()[0]  # re-paired jobs count as jobs
        grads = {layer: g.gradient(layer) for layer in LAYERS}
        for site in SITES:
            s, _, dz = latents_at(g, saes[site[0]], site[1])
            if s:
                attribution = (dz * (grads[site[0]][:, s] @ saes[site[0]].W_dec.T)).sum(1)
                total[site, category] += g.pair_effect(attribution).sum(0)
                gap[site, category] += g.gap.sum()
    out = {}
    for key, t in total.items():
        share = t / gap[key]
        out[key] = [(int(i), float(share[i])) for i in share.abs().topk(SHORTLIST).indices]
    return out


def pick_controls(groups, saes, chosen, rng):
    """Random latents matched on mean |partner - own| on the test prompts."""
    size, count = {}, defaultdict(int)
    for g in groups:
        for site in SITES:
            s, _, dz = latents_at(g, saes[site[0]], site[1])
            if s:
                key = site, g.rows[0]["category"]
                size[key] = size.get(key, 0) + dz.abs().sum((0, 1))
                count[key] += g.n
    controls = {}
    for key, picked in chosen.items():
        total = size[key].numpy() / count[key]
        targets = [total[i] for i, _ in picked if total[i] > 0]
        free = set(np.flatnonzero(total > 0)) - {i for i, _ in picked}
        controls[key] = []
        for t in rng.permutation(np.resize(targets, CONTROLS)):
            nearest = sorted(free, key=lambda i: abs(np.log(total[i] / t)))[:10]
            pick = int(rng.choice(nearest))
            free.remove(pick)
            controls[key].append(pick)
    return controls


def measure(groups, saes, chosen, controls, n_rows):
    """Real swaps on test prompts, in logits. NaN where the position is missing."""
    single = {k: np.full((n_rows, SHORTLIST + CONTROLS), np.nan) for k in chosen}
    sets = {k: np.full((n_rows, len(SETS)), np.nan) for k in chosen}
    for g in groups:
        everyone = torch.arange(2 * g.n)
        for site in SITES:
            layer, sae = site[0], saes[site[0]]
            key = site, g.rows[0]["category"]
            s, z, dz = latents_at(g, sae, site[1])
            if not s:
                continue
            ids = [i for i, _ in chosen[key]] + controls[key]
            d = dz[:, :, ids]
            # Skip prompts where the latent has the same value in both: effect is 0.
            prompt, which = torch.nonzero((d != 0).any(1), as_tuple=True)
            delta = d[prompt, :, which][..., None] * sae.W_dec[ids][which][:, None]
            change = torch.zeros(2 * g.n, len(ids))
            change[prompt, which] = g.change_from(layer, s[0], prompt, delta)
            single[key][g.index] = g.pair_effect(change).numpy()

            x = g.states[layer][:, s]
            dx, decoded = x.roll(g.n, 0) - x, dz @ sae.W_dec
            deltas = [dx, decoded, dx - decoded,
                      d[:, :, :SHORTLIST] @ sae.W_dec[ids[:SHORTLIST]],
                      d[:, :, SHORTLIST:] @ sae.W_dec[ids[SHORTLIST:]]]
            for j, delta in enumerate(deltas):
                sets[key][g.index, j] = g.pair_effect(
                    g.change_from(layer, s[0], everyone, delta)).numpy()
    return single, sets


def share_ci(effect, gap, words, n=4000, seed=0):
    """Share of gap per column with a 95% CI, resampling word pairs."""
    has = ~np.isnan(effect[:, 0])
    effect, gap, words = effect[has], gap[has], words[has]
    names = np.unique(words)
    e = np.stack([effect[words == w].sum(0) for w in names])
    t = np.array([gap[words == w].sum() for w in names])
    draw = np.random.default_rng(seed).integers(len(names), size=(n, len(names)))
    boot = e[draw].sum(1) / t[draw].sum(1)[:, None]
    return e.sum(0) / t.sum(), *np.percentile(boot, [2.5, 97.5], axis=0)


def top_words(groups, saes):
    """Function giving the subject words on which a latent is most active at a site."""
    total = defaultdict(dict)
    for g in groups:
        words = [r[f"{side}_word"] for side in ("female", "male") for r in g.rows]
        for site in SITES:
            s, z, _ = latents_at(g, saes[site[0]], site[1])
            if s:
                for w, a in zip(words, z.mean(1)):
                    old = total[site].get(w, (0, 0))
                    total[site][w] = (old[0] + a, old[1] + 1)
    mean = {site: (list(d), torch.stack([a / n for a, n in d.values()])) for site, d in total.items()}

    def describe(site, latent, k=6):
        words, a = mean[site]
        order = a[:, latent].argsort(descending=True)[:k]
        return " ".join(f"{words[i]}:{a[i, latent]:.1f}" for i in order if a[i, latent] > 0)
    return describe


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    lines = (ROOT / "data" / "prompts.jsonl").read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in lines]
    discovery = [r for r in rows if r["split"] == "discovery"]
    test = [r for r in rows if r["split"] == "test"]
    model, tokenizer = load()
    model.requires_grad_(False)
    saes = {layer: SAE(layer) for layer in LAYERS}

    # Job pairing is arbitrary, so rank job latents over several pairings.
    d_groups = make_groups(discovery + repaired_jobs(discovery), model, tokenizer)
    t_groups = make_groups(test, model, tokenizer)
    chosen = shortlist(d_groups, saes)
    controls = pick_controls(t_groups, saes, chosen, np.random.default_rng(0))
    single, sets = measure(t_groups, saes, chosen, controls, len(test))

    gap = np.zeros(len(test))
    for g in t_groups:
        gap[g.index] = g.gap
    words = np.array([r["female_word"] for r in test])
    describe = top_words(d_groups + t_groups, saes)

    nodes, set_rows = [], []
    print(f"{'layer position':16}{'category':10}{'confirmed':>10}{'best control':>13}   "
          + "".join(f"{n:>13}" for n in SETS))
    for site in SITES:
        for c in CATEGORIES:
            key = site, c
            effect, lo, hi = share_ci(single[key], gap, words)
            limit = np.abs(effect[SHORTLIST:]).max()
            for rank, (latent, attribution) in enumerate(chosen[key]):
                sign = np.sign(attribution)
                confirmed = min(sign * lo[rank], sign * hi[rank]) > 0 and abs(effect[rank]) > limit
                nodes.append({
                    "layer": site[0], "position": site[1], "category": c, "latent": latent,
                    "rank": rank + 1, "discovery_attribution": attribution,
                    "test_effect": effect[rank], "ci_low": lo[rank], "ci_high": hi[rank],
                    "largest_control": limit, "confirmed": confirmed,
                    "top_words": describe(site, latent)})
            share, set_lo, set_hi = share_ci(sets[key], gap, words)
            for j, name in enumerate(SETS):
                set_rows.append({"layer": site[0], "position": site[1], "category": c,
                                 "swapped": name, "share": share[j],
                                 "ci_low": set_lo[j], "ci_high": set_hi[j]})
            n = sum(r["confirmed"] for r in nodes[-SHORTLIST:])
            print(f"{f'{site[0]} {site[1]}':16}{c:10}{n:>10}{limit:>13.1%}   "
                  + "".join(f"{v:>13.0%}" for v in share))

    write_csv(ROOT / "results" / "nodes.csv", nodes)
    write_csv(ROOT / "results" / "node_sets.csv", set_rows)


if __name__ == "__main__":
    main()

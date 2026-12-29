"""Step 7: are the circuits sufficient and necessary?

Start from a full swap of the subject word at layer 3, which moves nearly the whole
she/he gap. Then, at layers 3, 8 and 11, filter what may pass on to later layers:

  keep only (sufficiency)  only the circuit's latents may change; all else is reset
                           to its original value. High = the circuit is enough.
  remove (necessity)       the circuit's latents are reset; all else may change.
                           Low = the signal needs the circuit.

Bars, fixed before running: sufficient if keeping it moves at least 80% of the gap,
necessary if at most 20% still moves without it.

Circuits:
  core      the latents traced in step 6
  extended  core, plus each word's 5 most active latents on the subject at layers 3
            and 8, plus the 20 latents shortlisted on discovery at every other site
  random    3 circuits of the same size as each, from latents that also differ
            between the paired prompts
  all       every latent, i.e. everything except the SAE error

Usage: python validate_circuits.py   ->  results/validation.csv
"""

import os
os.environ.setdefault("USE_TF", "0")  # skip transformers' slow TensorFlow import

import csv
import json
from collections import defaultdict

import numpy as np
import torch

from find_edges import LATE, MIDDLE
from find_nodes import CATEGORIES, SITES, latents_at, make_groups, share_ci, slots, write_csv
from locate_signal import ROOT, load, run_blocks
from saes import LAYERS, SAE

DRAWS, OWN = 3, {"core": {3: 1}, "extended": {3: 5, 8: 5}}
SUFFICIENT, NECESSARY = 0.8, 0.2


def fixed_latents():
    """{circuit: {category: {site: latents}}}, not counting each word's own latents."""
    core = defaultdict(list)
    for layer, position, latent in MIDDLE + LATE:
        core[layer, position].append(latent)
    extended = {c: {s: list(v) for s, v in core.items()} for c in CATEGORIES}
    with (ROOT / "results" / "nodes.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):  # shortlists were ranked on discovery prompts
            site = int(r["layer"]), r["position"]
            if site[1] != "subject":
                ids = extended[r["category"]].setdefault(site, [])
                if int(r["latent"]) not in ids:
                    ids.append(int(r["latent"]))
    return {"core": {c: dict(core) for c in CATEGORIES}, "extended": extended}


def subject_activity(groups, saes):
    """Mean activation of every latent on each word: {(layer, word): (24576,)}."""
    total, count = {}, defaultdict(int)
    for g in groups:
        for layer in (3, 8):
            z = latents_at(g, saes[layer], "subject")[1][:, 0]
            for w, a in zip(prompt_words(g), z):
                total[layer, w] = total.get((layer, w), 0) + a
                count[layer, w] += 1
    return {k: v / count[k] for k, v in total.items()}


def prompt_words(g):
    return [r[f"{side}_word"] for side in ("female", "male") for r in g.rows]


def random_fixed(fixed, groups, saes, rng):
    """Replace each latent with one that differs by a similar amount between pairs."""
    out = {}
    for c, sites in fixed.items():
        out[c] = {}
        for (layer, position), ids in sites.items():
            size = sum(latents_at(g, saes[layer], position)[2].abs().sum((0, 1)) for g in groups
                       if g.rows[0]["category"] == c and slots(position, g.subject, g.n_tokens))
            size = size.numpy()
            free = set(np.flatnonzero(size > 0)) - set(ids)
            picks = []
            for i in ids:
                target = max(size[i], 1e-3)
                nearest = sorted(free, key=lambda j: abs(np.log(size[j] / target)))[:10]
                picks.append(int(rng.choice(nearest)))
                free.remove(picks[-1])
            out[c][layer, position] = picks
    return out


def own_latents(activity, k, rng=None):
    """Each word's k most active latents, or k random other active ones."""
    out = {}
    for key, a in activity.items():
        n = k.get(key[0], 0)
        top = a.topk(n).indices.tolist() if n else []
        if rng is not None and n:
            others = sorted(set(torch.nonzero(a).flatten().tolist()) - set(top))
            top = rng.choice(others, n, replace=False).tolist()
        out[key] = top
    return out


def layer_mask(g, circuit, layer):
    """Circuit members at a layer: latent ids, and mask (2n, tokens, ids) from the subject on."""
    fixed, own = circuit
    sites = {p: ids for (l, p), ids in fixed[g.rows[0]["category"]].items() if l == layer}
    words = prompt_words(g)
    pairs = [set(own.get((layer, words[i]), [])) | set(own.get((layer, words[(i + g.n) % (2 * g.n)]), []))
             for i in range(2 * g.n)]
    ids = sorted(set().union(*sites.values(), *pairs))
    column = {latent: j for j, latent in enumerate(ids)}
    mask = torch.zeros(2 * g.n, g.n_tokens - g.subject, len(ids))
    for position, members in sites.items():
        for s in slots(position, g.subject, g.n_tokens):
            mask[:, s - g.subject, [column[i] for i in members]] = 1
    for i, members in enumerate(pairs):
        mask[i, 0, [column[j] for j in members]] = 1
    return ids, mask


def restrict(g, sae, h, circuit, mode):
    """Filter the change in h at this layer through the circuit's latents."""
    clean = g.states[sae.layer]
    new, old = h[:, g.subject:], clean[:, g.subject:]
    if circuit == "all":
        passed = (sae.encode(new) - sae.encode(old)) @ sae.W_dec
    else:
        ids, mask = layer_mask(g, circuit, sae.layer)
        W, b = sae.W_enc[:, ids], sae.b_enc[ids]
        z = [torch.relu((x - x.mean(-1, keepdim=True) - sae.b_dec) @ W + b) for x in (new, old)]
        passed = ((z[0] - z[1]) * mask) @ sae.W_dec[ids]
    out = h.clone()
    out[:, g.subject:] = old + passed if mode == "keep" else new - passed
    return out


@torch.no_grad()
def run(g, saes, conditions):
    """Movement of the gap (n, conditions). A condition is (circuit, mode, layers)."""
    h = g.states[3].clone()
    h[:, g.subject] = h[:, g.subject].roll(g.n, 0)
    h = [h] * len(conditions)
    for layer, stop in zip(LAYERS, (*LAYERS[1:], 12)):
        h = [restrict(g, saes[layer], x, circuit, mode) if layer in layers else x
             for x, (circuit, mode, layers) in zip(h, conditions)]
        x = torch.cat(h)
        for block in g.model.transformer.h[layer:stop]:
            x = block(x)
            x = x[0] if isinstance(x, tuple) else x
        h = list(x.split(2 * g.n))
    return torch.stack([g.pair_effect(g.logit_diff(x) - g.clean) for x in h], 1).numpy()


def main():
    lines = (ROOT / "data" / "prompts.jsonl").read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in lines]
    model, tokenizer = load()
    model.requires_grad_(False)
    saes = {layer: SAE(layer) for layer in LAYERS}
    split_rows = {s: [r for r in rows if r["split"] == s] for s in ("discovery", "test")}
    groups = {s: make_groups(r, model, tokenizer) for s, r in split_rows.items()}
    activity = subject_activity(groups["discovery"] + groups["test"], saes)

    rng = np.random.default_rng(0)
    fixed = fixed_latents()
    circuits = {n: (fixed[n], own_latents(activity, OWN[n])) for n in fixed}
    circuits["all"] = "all"
    names = [("everything", None, "keep", ())]
    names += [(n, circuits[n], mode, layers) for n in circuits for mode in ("keep", "remove")
              for layers in (LAYERS, (3,), (8,), (11,))]
    randoms = [(f"random {n} {d}", (random_fixed(fixed[n], groups["test"], saes, rng),
                                    own_latents(activity, OWN[n], rng)), mode, LAYERS)
               for n in fixed for d in range(DRAWS) for mode in ("keep", "remove")]

    results = []
    for split in ("discovery", "test"):
        # Discovery only needs the headline conditions, to compare with test.
        todo = names + randoms if split == "test" else [x for x in names if x[3] in ((), LAYERS)]
        effect = np.zeros((len(split_rows[split]), len(todo)))
        gap = np.zeros(len(effect))
        for g in groups[split]:
            effect[g.index] = run(g, saes, [x[1:] for x in todo])
            gap[g.index] = g.gap
        category = np.array([r["category"] for r in split_rows[split]])
        words = np.array([r["female_word"] for r in split_rows[split]])
        for c in CATEGORIES:
            k = category == c
            for (n, _, mode, layers), share, lo, hi in zip(todo, *share_ci(effect[k], gap[k], words[k])):
                results.append({"split": split, "category": c, "circuit": n, "mode": mode,
                                "layers": " ".join(map(str, layers)), "share": share,
                                "ci_low": lo, "ci_high": hi})
    write_csv(ROOT / "results" / "validation.csv", results)

    look = {(r["split"], r["category"], r["circuit"], r["mode"], r["layers"]): r for r in results}
    every = " ".join(map(str, LAYERS))
    for n in ("core", "extended"):
        sizes = {c: sum(len(v) for v in fixed[n][c].values()) for c in CATEGORIES}
        print(f"{n}: {sizes} latents, plus {OWN[n]} per word on the subject")
    for mode, title in (("keep", "KEEP ONLY the circuit (sufficient if >= 80%)"),
                        ("remove", "REMOVE the circuit (necessary if <= 20%)")):
        print(f"\n{title}\n{'':22}" + "".join(f"{c:>22}" for c in CATEGORIES))
        print(f"  {'no filter':20}" + "".join(
            f"{look['test', c, 'everything', 'keep', '']['share']:22.0%}" for c in CATEGORIES))
        for n in ("core", "extended", "all"):
            for split in ("test", "discovery"):
                cells = [look[split, c, n, mode, every] for c in CATEGORIES]
                print(f"  {n + ' (' + split + ')':20}" + "".join(
                    f"{r['share']:9.0%} [{r['ci_low']:4.0%},{r['ci_high']:4.0%}]" for r in cells))
            if n != "all":
                print(f"  {'random ' + n:20}" + "".join(f"{x:>22}" for x in [
                    " ".join(f"{look['test', c, f'random {n} {d}', mode, every]['share']:.0%}"
                             for d in range(DRAWS)) for c in CATEGORIES]))
            for layer in LAYERS:
                print(f"    {'layer ' + str(layer) + ' only':18}" + "".join(
                    f"{look['test', c, n, mode, str(layer)]['share']:22.0%}" for c in CATEGORIES))


if __name__ == "__main__":
    main()

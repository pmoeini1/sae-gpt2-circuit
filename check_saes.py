"""Step 3: do the she/he gaps survive when SAE reconstructions replace activations?

Reconstructions are inserted at every token except BOS, one layer at a time and
then at all three layers together.

Usage: python check_saes.py   ->  results/sae_check.csv
"""

import os
os.environ.setdefault("USE_TF", "0") 

import csv
import json

import numpy as np
import torch
from transformers import GPT2LMHeadModel, GPT2TokenizerFast

from check_behavior import CATEGORIES, ROOT, SPLITS, score
from saes import LAYERS, SAE, edit_residual


def pair_scores(rows, model, tokenizer):
    """Female and male logit differences, shape (2, n_pairs)."""
    return np.stack([score([r[f"{side}_prompt"] for r in rows], model, tokenizer)[0]
                     for side in ("female", "male")])


@torch.no_grad()
def residuals(rows, model, tokenizer):
    """Residual stream at the subject and final tokens: {layer: {position: tensor}}."""
    out = {layer: {"subject": [], "final": []} for layer in LAYERS}
    for r in rows:
        for side in ("female", "male"):
            ids = [tokenizer.bos_token_id] + tokenizer.encode(r[f"{side}_prompt"])
            hidden = model(torch.tensor([ids]), output_hidden_states=True).hidden_states
            for layer in LAYERS:  # hidden_states[L] is the input to block L
                out[layer]["subject"].append(hidden[layer][0, r["subject_pos"] + 1])
                out[layer]["final"].append(hidden[layer][0, -1])
    return {l: {p: torch.stack(v) for p, v in d.items()} for l, d in out.items()}


def reconstruction_quality(sae, x):
    """Fraction of variance explained, and mean number of active latents."""
    latents = sae.encode(x)
    error = (x - sae.decode(latents, x)).pow(2).sum()
    # The per-token mean is restored exactly by decode, so exclude it here.
    centered = x - x.mean(-1, keepdim=True)
    total = (centered - centered.mean(0)).pow(2).sum()
    return (1 - error / total).item(), (latents > 0).sum(-1).float().mean().item()


def main():
    lines = (ROOT / "data" / "prompts.jsonl").read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in lines]
    tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
    model = GPT2LMHeadModel.from_pretrained("gpt2").eval()
    saes = {layer: SAE(layer) for layer in LAYERS}

    print("Reconstruction quality")
    x = residuals(rows, model, tokenizer)
    for layer in LAYERS:
        for position in ("subject", "final"):
            ev, l0 = reconstruction_quality(saes[layer], x[layer][position])
            print(f"  layer {layer:2} {position:8} variance explained {ev:4.0%}   "
                  f"active latents {l0:5.1f}")

    conditions = {f"SAE layer {l}": {l: s.reconstruct} for l, s in saes.items()}
    conditions["SAE all three"] = {l: s.reconstruct for l, s in saes.items()}
    for l, s in saes.items():
        conditions[f"no latents layer {l}"] = {
            l: lambda x, s=s: s.b_dec + x.mean(-1, keepdim=True)}

    clean = pair_scores(rows, model, tokenizer)
    results = []
    for name, edits in conditions.items():
        with edit_residual(model, edits):
            new = pair_scores(rows, model, tokenizer)
        for c in CATEGORIES:
            for s in SPLITS:
                k = np.array([r["category"] == c and r["split"] == s for r in rows])
                clean_gap, new_gap = clean[0, k] - clean[1, k], new[0, k] - new[1, k]
                results.append({
                    "condition": name, "category": c, "split": s,
                    "clean_gap": clean_gap.mean(), "sae_gap": new_gap.mean(),
                    "retained": new_gap.mean() / clean_gap.mean(),
                    "right_direction": (new_gap > 0).mean(),
                    # Overall drift toward she (+) or he (-), which gaps hide.
                    "shift": (new[:, k] - clean[:, k]).mean(),
                })

    out = ROOT / "results" / "sae_check.csv"
    out.parent.mkdir(exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)

    print("\nShare of the clean gap retained (share of pairs in the right direction)")
    print(f"  {'condition':20}" + "".join(f"{c + ' ' + s[:4]:>15}" for c in CATEGORIES for s in SPLITS))
    for name in conditions:
        cells = [f"{r['retained']:.0%} ({r['right_direction']:.0%})"
                 for r in results if r["condition"] == name]
        print(f"  {name:20}" + "".join(f"{c:>15}" for c in cells))


if __name__ == "__main__":
    main()

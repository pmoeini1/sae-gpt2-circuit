"""Pretrained residual-stream SAEs for GPT-2 small 
"""

from contextlib import contextmanager

import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

REPO = "jbloom/GPT2-Small-SAEs-Reformatted"
REVISION = "57d08a4fd333fbf18caf3fbea63ceeb88e2f50d9"
LAYERS = (3, 8, 11)


class SAE:
    """x is a raw Hugging Face residual stream activation, shape (..., 768).

    The SAEs were trained on TransformerLens activations, whose mean over the 768
    dimensions is removed. GPT-2 ignores that mean (every reader applies LayerNorm
    first), but the SAE does not, so it is removed here and restored by decode.
    """

    def __init__(self, layer):
        path = hf_hub_download(REPO, f"blocks.{layer}.hook_resid_pre/sae_weights.safetensors",
                               revision=REVISION)
        w = load_file(path)
        self.layer = layer
        self.W_enc, self.b_enc = w["W_enc"], w["b_enc"]
        self.W_dec, self.b_dec = w["W_dec"], w["b_dec"]

    def encode(self, x):
        x = x - x.mean(-1, keepdim=True)
        return torch.relu((x - self.b_dec) @ self.W_enc + self.b_enc)

    def decode(self, latents, x):
        """Reconstruct x from latents; x supplies only its mean."""
        return latents @ self.W_dec + self.b_dec + x.mean(-1, keepdim=True)

    def reconstruct(self, x):
        return self.decode(self.encode(x), x)


@contextmanager
def edit_residual(model, edits):
    """Within the block, replace the input of block L with edits[L](input).

    Position 0 (the BOS token) is left alone: its activations are huge and unlike
    any other token's, and SAEs reconstruct them badly.
    """
    def make_hook(edit):
        def hook(module, args):
            x = args[0].clone()
            x[:, 1:] = edit(x[:, 1:])
            return (x, *args[1:])
        return hook

    handles = [model.transformer.h[layer].register_forward_pre_hook(make_hook(edit))
               for layer, edit in edits.items()]
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()

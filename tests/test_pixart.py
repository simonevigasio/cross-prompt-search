"""PixArt-α observer (cps/pixart.py) against the official PixArtTransformer2DModel.forward, on a
tiny random-weight model (no downloads). Needs diffusers (.venv-cola / the cluster venv).

    .venv-cola/bin/python -m pytest -q tests/test_pixart.py
"""

import pytest
import torch

pytest.importorskip("diffusers")
from diffusers import PixArtTransformer2DModel   # noqa: E402

from cps.pixart import PixArtObserver   # noqa: E402

LAYERS = 3


@pytest.fixture(scope="module")
def obs():
    torch.manual_seed(0)
    tr = PixArtTransformer2DModel(sample_size=8, num_layers=LAYERS, num_attention_heads=2, attention_head_dim=8,
                                  in_channels=4, out_channels=8, patch_size=2, caption_channels=12,
                                  cross_attention_dim=16, norm_type="ada_norm_single", use_additional_conditions=False)
    for p in tr.parameters():           # upstream zero-inits several layers; make every path non-trivial
        p.data.add_(0.05 * torch.randn_like(p))
    return PixArtObserver(tr.eval().requires_grad_(False), timestep=999)


def official(obs, C, latent):
    outs = []
    hooks = [b.register_forward_hook(lambda m, i, o: outs.append(o)) for b in obs.tr.transformer_blocks]
    try:
        obs.tr(latent, encoder_hidden_states=C, timestep=torch.full((latent.shape[0],), 999),
               added_cond_kwargs={"resolution": None, "aspect_ratio": None})
    finally:
        for h in hooks:
            h.remove()
    return [obs.tr.pos_embed(latent)] + outs


@torch.no_grad()
def test_hidden_matches_official_forward(obs):
    g = torch.Generator().manual_seed(1)
    C = torch.randn(2, 5, 12, generator=g)
    k = torch.randn(2, obs.n_rows, obs.d_e, generator=g)
    ref = official(obs, C, obs.unpatchify(k))
    for layer in range(LAYERS + 1):
        h = obs.hidden(C, k, layer)
        assert ((h - ref[layer]).norm() / ref[layer].norm()).item() < 1e-5, layer
    h64 = obs.double().hidden(C.double(), k.double(), LAYERS)
    assert ((h64.float() - ref[-1]).norm() / ref[-1].norm()).item() < 1e-5
    assert not torch.allclose(obs.hidden(C[:1], k[:1], 1), obs.hidden(C[1:], k[:1], 1))   # the prompt matters


@torch.no_grad()
def test_patch_order_matches_the_conv_and_the_whitener(obs):
    k = torch.randn(1, obs.n_rows, obs.d_e, generator=torch.Generator().manual_seed(2))
    rows = obs.tr.pos_embed(obs.unpatchify(k))
    base = obs.tr.pos_embed(obs.unpatchify(torch.zeros_like(k)))
    W = obs.tr.pos_embed.proj.weight.reshape(-1, obs.d_e).T                 # (16, width)
    assert torch.allclose(rows - base, k @ W, atol=1e-5)
    M, M_inv = obs.code_whitener(torch.float64)
    R = M @ W.double()
    assert torch.allclose(R @ R.T, torch.eye(R.shape[0], dtype=torch.float64), atol=1e-8)

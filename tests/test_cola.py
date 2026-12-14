"""Cola DLM observer (cps/cola.py) against the official ColaDiTModel.forward. Needs
rotary-embedding-torch (.venv-cola) and the downloaded checkpoint; skipped otherwise.

    .venv-cola/bin/python -m pytest -q tests/test_cola.py
"""

import pytest
import torch

pytest.importorskip("rotary_embedding_torch")
from cps.cola import PROMPTS, T_MAX, load_cola   # noqa: E402

N_LAYERS = 3


@pytest.fixture(scope="module")
def obs():
    try:
        o, _ = load_cola(N_LAYERS)
    except Exception as e:   # not downloaded / offline
        pytest.skip(f"Cola DLM not available: {e}")
    return o


def official_hidden(obs, C, v):
    """Block outputs of the first generated block, by the official forward with KV cache."""
    dit, P, J = obs.dit, C.shape[0], v.shape[0]
    outs = []
    hooks = [b.register_forward_hook(lambda m, i, o: outs.append(o)) for b in dit.blocks]
    try:
        for b in dit.blocks:
            b.set_kv_cache(True)
        shape = torch.tensor([[P]])
        dit(txt=C, txt_shape=shape, txt_q_shape=shape, timestep=torch.zeros(P), update_kv=True, use_kv_cache=True)
        outs.clear()
        dit(txt=v, txt_shape=torch.tensor([[P + J]]), txt_q_shape=torch.tensor([[J]]),
            timestep=torch.full((J,), T_MAX), use_kv_cache=True)
    finally:
        for h in hooks:
            h.remove()
        for b in dit.blocks:
            b.set_kv_cache(False)
    return [dit.txt_in.proj(v)] + outs


def test_prompts_fill_whole_blocks(obs):
    for p in PROMPTS:
        assert len(obs.tokenize(p)) % obs.block_size == 0, p


@torch.no_grad()
def test_hidden_matches_official_forward(obs):
    ids = obs.tokenize(PROMPTS[0])
    C = obs.encode(ids)
    v = torch.randn(obs.block_size, obs.d_e, generator=torch.Generator().manual_seed(0))
    ref = official_hidden(obs, C, v)
    for layer in range(N_LAYERS + 1):
        h = obs.hidden(C[None], v[None], layer)[0]
        err = ((h - ref[layer]).norm() / ref[layer].norm()).item()
        assert err < 1e-5, (layer, err)
    # batched: two different prompts in one call
    C2 = obs.encode(obs.tokenize(PROMPTS[1]))
    h2 = obs.hidden(torch.stack([C, C2]), torch.stack([v, v]), N_LAYERS)
    assert ((h2[0] - ref[-1]).norm() / ref[-1].norm()).item() < 1e-5
    assert not torch.allclose(h2[0], h2[1])
    # float64 copy agrees
    o64 = obs.double()
    h64 = o64.hidden(C[None].double(), v[None].double(), N_LAYERS)[0]
    assert ((h64.float() - ref[-1]).norm() / ref[-1].norm()).item() < 1e-5


def test_code_whitener(obs):
    M, M_inv = obs.code_whitener(torch.float64)
    W = obs.dit.txt_in.proj.weight.T.double()
    R = M @ W
    assert torch.allclose(R @ R.T, torch.eye(R.shape[0], dtype=torch.float64), atol=1e-8)
    assert torch.allclose(M_inv @ M, torch.eye(M.shape[0], dtype=torch.float64), atol=1e-8)


@torch.no_grad()
def test_all_rows_match_one_official_pass(obs):
    """rows="all" against one official forward over [prefix; block] with the block-causal mask
    and per-token timesteps (0 on the prefix, T on the block): an independent path from the
    KV-cached one. The prefix rows do not depend on the noise."""
    ids = obs.tokenize(PROMPTS[0])
    C = obs.encode(ids)
    P, J = C.shape[0], obs.block_size
    v = torch.randn(J, obs.d_e, generator=torch.Generator().manual_seed(0))
    outs = []
    hooks = [obs.dit.txt_in.register_forward_hook(lambda m, i, o: outs.append(o[0]))]
    hooks += [b.register_forward_hook(lambda m, i, o: outs.append(o)) for b in obs.dit.blocks]
    shape = torch.tensor([[P + J]])
    try:
        obs.dit(txt=torch.cat([C, v]), txt_shape=shape, txt_q_shape=shape,
                timestep=torch.cat([torch.zeros(P), torch.full((J,), T_MAX)]))
    finally:
        for h in hooks:
            h.remove()
    w = torch.randn_like(v)
    for layer in range(N_LAYERS + 1):
        h = obs.hidden(C[None], v[None], layer, rows="all")[0]
        assert h.shape == (P + J, obs.dit.config.txt_dim)
        err = ((h - outs[layer]).norm() / outs[layer].norm()).item()
        assert err < 1e-5, (layer, err)
        assert torch.equal(h[:P], obs.hidden(C[None], w[None], layer, rows="all")[0, :P])
        assert torch.equal(h[P:], obs.hidden(C[None], v[None], layer)[0])

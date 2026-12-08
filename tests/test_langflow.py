"""LangFlow observer (cps/langflow.py) against the official LangFlow.forward (trust_remote_code,
pinned revision), layer by layer. Needs the checkpoint (536 MB); skipped when unavailable.

    .venv-cola/bin/python -m pytest -q tests/test_langflow.py
"""

import pytest
import torch

from cps.langflow import LANGFLOW_REPO, LANGFLOW_REVISION, PROMPTS, load_langflow
from cps.lm import jvp, math_attention

LAYERS = 3


@pytest.fixture(scope="module")
def both():
    from transformers import AutoModelForMaskedLM
    try:
        obs, info = load_langflow(LAYERS)
        ref = AutoModelForMaskedLM.from_pretrained(LANGFLOW_REPO, revision=LANGFLOW_REVISION, trust_remote_code=True,
                                                   torch_dtype=torch.float32).eval()
    except Exception as e:   # not downloaded / offline
        pytest.skip(f"LangFlow not available: {e}")
    return obs, info, ref


@torch.no_grad()
def test_hidden_matches_official_forward(both):
    obs, info, ref = both
    ids = obs.tokenize(PROMPTS[0])
    P = len(ids)
    J = obs.n_generated(P)
    v = torch.randn(1, J, obs.d_e, generator=torch.Generator().manual_seed(0))
    z = torch.cat([obs._alpha() * obs.embedding()[ids][None], v], dim=1)
    _, hs = ref(noisy_embeds=z, timesteps=torch.full((1,), info["gamma_1"]), output_hidden_states=True,
                return_dict=False)
    C = obs.encode(ids)[None]
    for layer in range(1, LAYERS + 1):
        h = obs.hidden(C, v, layer)
        r = hs[layer][:, P:]
        assert ((h - r).norm() / r.norm()).item() < 1e-5, layer
    h0 = obs.hidden(C, v, 0)
    sc = ref.backbone.self_cond_proj
    r0 = (z + sc(torch.cat([z, torch.zeros_like(z)], -1)))[:, P:]
    assert ((h0 - r0).norm() / r0.norm()).item() < 1e-6
    h64 = obs.double().hidden(C.double(), v.double(), LAYERS)
    assert ((h64.float() - hs[LAYERS][:, P:]).norm() / hs[LAYERS][:, P:].norm()).item() < 1e-5
    q = ids.clone()
    q[1] = obs.tokenize("house")[0]
    assert not torch.allclose(obs.hidden(obs.encode(q)[None], v, 1), obs.hidden(C, v, 1))   # the prompt matters


def test_derivatives_and_whitener(both):
    obs, _, _ = both
    ids = obs.tokenize(PROMPTS[1])
    C = obs.encode(ids)[None]
    J = obs.n_generated(len(ids))
    v = torch.randn(1, J, obs.d_e, generator=torch.Generator().manual_seed(1))
    F = lambda X: obs.hidden_from_code(C, X, 2)   # noqa: E731
    d = torch.randn_like(v)
    eps = 1e-3
    with torch.no_grad():
        fd = (F(v + eps * d) - F(v - eps * d)) / (2 * eps)
    jd = jvp(F, v, d)                              # forward mode through upstream's TorchScript helpers
    assert ((jd - fd).norm() / fd.norm()).item() < 1e-2
    x = v.clone().requires_grad_(True)             # double backward (the Hessian check), as cps/lm.py
    with math_attention():                         # does: the fused SDPA kernels have no 2nd derivative
        g = torch.autograd.grad(F(x).pow(2).sum(), x, create_graph=True)[0]
        hv = torch.autograd.grad(g, x, d)[0]
    assert torch.isfinite(hv).all()
    M, M_inv = obs.code_whitener(torch.float64)
    W = torch.eye(obs.d_e, dtype=torch.float64) + obs.bb.self_cond_proj.weight[:, :obs.d_e].double().T
    R = M @ W
    assert torch.allclose(R @ R.T, torch.eye(R.shape[0], dtype=torch.float64), atol=1e-6)

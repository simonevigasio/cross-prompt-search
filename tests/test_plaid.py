"""Plaid observer (cps/plaid.py) against upstream lib/models.py (.deps/plaid @ e7d5cf8).

Upstream needs flash-attn v1, apex and CUDA. Here its TransformerBlock runs on the CPU with
pure-PyTorch stand-ins for exactly those kernels (flash_attn_unpadded_qkvpacked_func, FusedMLP,
FusedRMSNorm), so the test checks the wiring this repo reimplements: parameter names, qkv layout,
rotary (upstream's own Rotary and its non-flash fallback), residual scaling and the MLP. With the
released weights present (.cache/plaid), it also checks they load strictly.

    .venv-cola/bin/python -m pytest -q tests/test_plaid.py
"""

import math
import sys
import types

import pytest
import torch
import torch.nn.functional as F

from cps.plaid import PLAID_SOURCE, PLAID_WEIGHTS, Block, Rotary

pytest.importorskip("mup")
if not (PLAID_SOURCE / "lib/models.py").exists():
    pytest.skip("Plaid source not cloned in .deps/plaid", allow_module_level=True)


def _stub_upstream_kernels():
    class FusedRMSNorm(torch.nn.Module):
        def __init__(self, dim, eps=1e-5):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(dim))
            self.eps = eps

        def forward(self, x):
            return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight

    class FusedMLP(torch.nn.Module):
        def __init__(self, dim, hidden, bias1=True, bias2=True, checkpoint_lvl=0):
            super().__init__()
            self.fc1 = torch.nn.Linear(dim, hidden, bias=bias1)
            self.fc2 = torch.nn.Linear(hidden, dim, bias=bias2)

        def forward(self, x):
            return self.fc2(F.gelu(self.fc1(x), approximate="tanh"))

    def flash_attn_unpadded_qkvpacked_func(qkv, cu_seqlens, max_seqlen, dropout_p, causal=False):
        out = []
        for a, b in zip(cu_seqlens[:-1].tolist(), cu_seqlens[1:].tolist()):
            q, k, v = (t.transpose(0, 1) for t in qkv[a:b].unbind(1))          # (h, L, d)
            att = (q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1]))
            if causal:
                att = att.masked_fill(torch.ones_like(att, dtype=torch.bool).triu(1), float("-inf"))
            out.append((att.softmax(-1) @ v).transpose(0, 1))
        return torch.cat(out)

    apex = types.ModuleType("apex")
    apex.normalization = types.ModuleType("apex.normalization")
    apex.normalization.FusedRMSNorm = FusedRMSNorm
    fa = types.ModuleType("flash_attn")
    fa.flash_attn_interface = types.ModuleType("flash_attn.flash_attn_interface")
    fa.flash_attn_interface.flash_attn_unpadded_qkvpacked_func = flash_attn_unpadded_qkvpacked_func
    fa.ops = types.ModuleType("flash_attn.ops")
    fa.ops.fused_dense = types.ModuleType("flash_attn.ops.fused_dense")
    fa.ops.fused_dense.FusedMLP = FusedMLP
    sys.modules.update({"apex": apex, "apex.normalization": apex.normalization, "flash_attn": fa,
                        "flash_attn.flash_attn_interface": fa.flash_attn_interface, "flash_attn.ops": fa.ops,
                        "flash_attn.ops.fused_dense": fa.ops.fused_dense})


@pytest.fixture(scope="module")
def upstream():
    _stub_upstream_kernels()
    sys.path.insert(0, str(PLAID_SOURCE))
    import lib.models
    import lib.rotary
    return lib.models, lib.rotary


@torch.no_grad()
def test_block_matches_upstream(upstream):
    models, rotary = upstream
    torch.manual_seed(0)
    dim, heads, L = 64, 4, 10
    ref = models.TransformerBlock(dim, heads, False, 0.3)
    for p in ref.parameters():
        p.data.normal_(0, 0.2)
    mine = Block(dim, heads, 0.3)
    mine.load_state_dict(ref.state_dict(), strict=True)
    x = torch.randn(2, L, dim)
    cos_sin = rotary.Rotary(dim // heads)(x)
    expected = ref(x, cos_sin)
    rope = Rotary(dim // heads)
    cos, sin = rope.cos_sin(L, x.dtype, x.device)
    got = mine(x, cos, sin)
    assert ((got - expected).norm() / expected.norm()).item() < 1e-5


def test_released_weights_load_strictly():
    if not (PLAID_WEIGHTS / "model.pt").exists():
        pytest.skip("Plaid weights not downloaded")
    from cps.plaid import load_plaid
    obs, info = load_plaid(2)
    assert math.isfinite(info["gamma_1"]) and obs.depth == 2
    ids = obs.tokenize(" The quick brown fox.")
    C = obs.encode(ids)
    v = torch.randn(1, 6, 16, generator=torch.Generator().manual_seed(0))
    h = obs.hidden(C[None], v, 2)
    assert h.shape == (1, 6, 2048) and torch.isfinite(h).all()

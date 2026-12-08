import math

import pytest
import torch

from cps.elf import NOISE_SCALE, load_observer
from cps.lm import LMConfig, bdot, jvp, lanczos_ritz, linearize, lm_solve, local_min_check
from cps.prompts import make_prompts

MAX_LEN = 20


@pytest.fixture(scope="module", params=["bottleneck", "direct"])
def setup(request):
    obs = load_observer(request.param, MAX_LEN, seed=0)
    p, _, _ = make_prompts(obs.tokenizer, "A cat sat on the mat.", [(1, "▁dog")])
    C_p = obs.encode(p)
    u = torch.randn(MAX_LEN - len(p), obs.d_e, generator=torch.Generator().manual_seed(3))
    return obs, C_p, u


def test_jvp_vjp_adjoint_and_finite_difference(setup):
    obs, C_p, u = setup
    G = obs.code_matrix()
    X = (NOISE_SCALE * u @ G)[None].repeat(2, 1, 1)
    F = lambda Xs: obs.hidden_from_code(C_p[None].expand(Xs.shape[0], -1, -1), Xs, 3)   # noqa: E731
    gen = torch.Generator().manual_seed(0)
    V = torch.randn(X.shape, generator=gen)
    _, jt = linearize(F, X)
    Jv = jvp(F, X, V)
    W = torch.randn(Jv.shape, generator=gen)
    lhs, rhs = bdot(Jv, W), bdot(V, jt(W))                      # <J v, w> = <v, J^T w>
    assert torch.allclose(lhs, rhs, rtol=1e-3), (lhs, rhs)
    eps = 1e-2
    with torch.no_grad():
        fd = (F(X + eps * V) - F(X - eps * V)) / (2 * eps)
    assert ((fd - Jv).norm() / Jv.norm()).item() < 1e-2


def test_lm_solves_control_from_random_start(setup):
    """q = p from random starts: the minimum is 0. Layer 2."""
    obs, C_p, u = setup
    layer = 2
    with torch.no_grad():
        T = obs.hidden(C_p[None], u[None], layer)
    D, rms = T[0].numel(), (T.norm() / math.sqrt(T[0].numel())).item()
    G = obs.code_matrix()
    X0 = NOISE_SCALE * torch.randn(2, *u.shape, generator=torch.Generator().manual_seed(5)) @ G
    F_of = lambda idx: (lambda Xs: obs.hidden_from_code(C_p[None].expand(Xs.shape[0], -1, -1), Xs, layer) - T)   # noqa: E731
    X, info = lm_solve(F_of, X0, D, rms, LMConfig(max_iters=60))
    assert (info["r_final"] / rms).max() < 1e-4, (info["r_final"] / rms, info["reason"])


def test_lanczos_extremes_of_known_matrix():
    d = torch.tensor([[-2.0, 0.5, 1.0, 3.0, 7.0]]).double()
    ritz = lanczos_ritz(lambda V: d * V, torch.zeros(1, 5, dtype=torch.float64), 5, torch.Generator().manual_seed(0))
    assert torch.allclose(ritz[0, [0, -1]], torch.tensor([-2.0, 7.0]).double(), atol=1e-8)


def test_local_min_check_on_toys():
    cfg = LMConfig(check_power=20, check_lanczos=4)
    # least squares F = A x - b at its minimizer: stationary, positive curvature
    gen = torch.Generator().manual_seed(0)
    A = torch.randn(8, 4, generator=gen, dtype=torch.float64)
    b = torch.randn(8, generator=gen, dtype=torch.float64)
    xs = torch.linalg.lstsq(A, b[:, None]).solution[:, 0]
    out = local_min_check(lambda X: X @ A.T - b, xs[None], cfg)
    assert out["stationarity"].item() < 1e-6 and out["hess_min_rel"].item() > 0
    # F = x^2 - 1 at x = 0: stationary but a local maximum of f = (x^2 - 1)^2 / 2
    out = local_min_check(lambda X: X ** 2 - 1, torch.zeros(1, 3, dtype=torch.float64), cfg)
    assert out["stationarity"].item() < 1e-6 and out["hess_min_rel"].item() < 0


@pytest.fixture(scope="module")
def bn767():
    obs = load_observer("bn767", MAX_LEN, seed=0)
    p, qs, _ = make_prompts(obs.tokenizer, "A cat sat on the mat.", [(1, "▁dog")])
    return obs, p, qs


def test_code_whitener(bn767):
    """k = w M: the code-to-row map w -> w M P2 has orthonormal rows, and H is unchanged."""
    obs, p, _ = bn767
    M, M_inv = obs.code_whitener(torch.float64)
    P2 = obs.elf.text_proj.proj2.weight.T.double()
    assert torch.linalg.svdvals(P2).max() / torch.linalg.svdvals(P2).min() > 100   # the reason for whitening
    R = M @ P2
    assert torch.allclose(R @ R.T, torch.eye(R.shape[0], dtype=torch.float64), atol=1e-8)
    assert torch.allclose(M_inv @ M, torch.eye(M.shape[0], dtype=torch.float64), atol=1e-8)
    C = obs.encode(p)[None]
    k = NOISE_SCALE * torch.randn(1, MAX_LEN - C.shape[1], obs.d_e, generator=torch.Generator().manual_seed(1)) \
        @ obs.code_matrix()
    w = k @ M_inv.float()
    a, b = obs.hidden_from_code(C, k, 2), obs.hidden_from_code(C, w @ M.float(), 2)
    assert ((a - b).norm() / a.norm()).item() < 1e-5
    assert load_observer("direct", MAX_LEN, seed=0).code_whitener() is None


@pytest.mark.parametrize("layer", [0, 1])
def test_search_layer_bn767_whitened(bn767, layer):
    """bn767 (cond(P2) ~ 1e3): with the whitened code the control q = p reaches the float32
    floor from random starts, and at layer 0 (prompt-independent) the swap's start v = u stays
    at its exact solution (no Adam warm-up on it)."""
    from cps.many import ManyConfig, search_layer
    from cps.search import double_observer
    obs, p, qs = bn767
    C_p = obs.encode(p)
    C_qs = torch.stack([obs.encode(qs[0]), C_p])                        # one swap + the control
    u = torch.randn(MAX_LEN - len(p), obs.d_e, generator=torch.Generator().manual_seed(3))
    res = search_layer(obs, double_observer(obs), C_p, u, C_qs, layer,
                       ManyConfig(n_random_starts=2, chunk=8, check_chunk=8), log=lambda s: None)
    rel = res["r_final"] / res["target_rms"]
    assert rel[-1, 1:].max() < 1e-5, rel                               # control, random starts
    if layer == 0:
        assert rel[0, 0] < 1e-5, rel                                    # swap, start v = u

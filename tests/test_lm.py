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

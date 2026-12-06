import torch

from cps.elf import load_observer
from cps.prompts import make_prompts
from cps.search import SearchConfig, double_observer, residual, search

MAX_LEN = 20


def setup(variant):
    obs = load_observer(variant, MAX_LEN, seed=0)
    p, qs, _ = make_prompts(obs.tokenizer, "A cat sat on the mat.", [(1, "▁dog")])
    C_p, C_qs = obs.encode(p), torch.stack([obs.encode(q) for q in qs])
    u = torch.randn(MAX_LEN - len(p), obs.d_e, generator=torch.Generator().manual_seed(3))
    return obs, C_p, C_qs, u


def test_residual_normalization():
    a, b = torch.zeros(2, 3, 4), torch.ones(1, 3, 4) * 2.0
    assert torch.allclose(residual(a, b), torch.tensor([2.0, 2.0]))   # ||.||_F / sqrt(12) = 2


def test_layer0_is_solvable_from_random_starts():
    """H^0 ignores the prompt, so a collision exists (v = u, or anything with the same
    image); random starts must find r ~ 0, a check of the optimizer and of the loss."""
    for variant in ["bottleneck", "direct"]:
        obs, C_p, C_qs, u = setup(variant)
        # Same optimizer shape as the experiment (Adam, then L-BFGS). Adam alone moves each
        # code coordinate by at most ~lr per step, which cannot cover the ~10-15 units
        # between a random start's code and the solution in 300 small steps.
        cfg = SearchConfig(steps=300, lr=0.1, n_random_starts=2, lbfgs_iters=50, log_every=1000)
        res = search(obs, C_p, u, C_qs, 0, cfg, obs64=double_observer(obs), verbose=False)
        # v = u start is exact up to float32 rounding (code k = sigma u G formed in float32)
        assert res.init_residual[0, 0] < 1e-5 * res.target_rms
        assert res.best_residual[0, 1:].max() < 1e-2 * res.target_rms, res.best_residual
        # the recovered noise reproduces the residual in the float64 model (the float32
        # recheck may not: for the direct model v can be large and float32 cancels)
        best = res.best_residual.min(1).values
        assert (res.verified64 - best).abs().max() < 1e-5 * res.target_rms, (res.verified64, best)


def test_batched_equals_single():
    """Different (q, start) batch elements must not interact."""
    obs, C_p, C_qs, u = setup("direct")
    cfg = SearchConfig(steps=5, n_random_starts=2, log_every=1000)
    both = search(obs, C_p, u, torch.cat([C_qs, C_p[None]]), 2, cfg, verbose=False)
    one = search(obs, C_p, u, C_qs, 2, cfg, verbose=False)
    assert torch.allclose(both.best_residual[0], one.best_residual[0], rtol=1e-5, atol=1e-7)

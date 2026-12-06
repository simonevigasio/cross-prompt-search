"""Cross-prompt noise search.

For a fixed layer l, observed prompt p with noise u, and candidate prompts q_1..q_Q:

    r_l(q, v) = || H_p^l(theta, u) - H_q^l(theta, v) ||_F / sqrt(D),   D = J * 768

and we minimize r_l(q, .) over v in R^{J x d_e} from several starts per q.

Parametrization (``param``):
* "noise": optimize v directly.
* "code" (default): H^l depends on v only through the linear code k = sigma v G
  (cps/elf.py). Optimizing k gives the same minimum value (min over v = min over k in
  the image of G) but removes G's conditioning from the problem: for the direct model
  cond(G) ~ 1e6, which makes v-space descent stall. The noise is recovered as the
  minimum-norm solution of sigma v G = k (the most likely N(0, I) noise with that code)
  and the residual is recomputed from that v ("verified", float32 and float64).

All (q, start) pairs run as one batch. Different batch elements never interact, and
Adam is element-wise, so this is K*Q independent optimizations sharing one pass.
"""

import copy
from dataclasses import dataclass, field
import math
import time

import torch

from cps.elf import NOISE_SCALE


@dataclass
class SearchConfig:
    param: str = "code"               # "code" or "noise"
    steps: int = 300                  # Adam steps
    lr: float = 0.05
    lr_final_frac: float = 0.01       # cosine decay from lr to lr * lr_final_frac
    n_random_starts: int = 4          # N(0, I) starts in noise space; start 0 is always v = u
    start_seed: int = 1000
    log_every: int = 10
    # Phase 2: L-BFGS (strong Wolfe) on sum_b w_b * r_b^2, w_b = 1 / max(r_b, floor)^2 at
    # the start of each chunk. The problems are separable, so positive weights leave each
    # problem's minimizers unchanged; they only stop large residuals dominating the shared
    # line search. r^2 has the same minimizers as r and is smooth at r = 0.
    lbfgs_iters: int = 0              # total L-BFGS iterations (0 = Adam only)
    lbfgs_chunk: int = 25             # iterations per chunk (history reset, weights refreshed)
    lbfgs_weight_floor: float = 1e-5  # floor = lbfgs_weight_floor * RMS(H_p)


@dataclass
class SearchResult:
    layer: int
    D: int
    target_rms: float                 # ||H_p^l||_F / sqrt(D)
    init_residual: torch.Tensor       # (Q, S) r at the starting points
    best_residual: torch.Tensor       # (Q, S) best r reached by each start (optimized variable)
    final_residual: torch.Tensor      # (Q, S) r at the last step
    best_v: torch.Tensor              # (Q, J, d_e) noise of the best start (float64)
    best_v_rms: torch.Tensor          # (Q,) ||v*||_F / sqrt(J d_e) (a N(0, I) draw has ~1)
    best_v_dist_u: torch.Tensor       # (Q,) ||v* - u||_F / sqrt(J d_e)
    verified: torch.Tensor            # (Q,) r recomputed from best_v rounded to float32, float32 forward
    verified64: torch.Tensor          # (Q,) same in float64 (model, target and v in double)
    curve_steps: list = field(default_factory=list)
    curve: list = field(default_factory=list)   # per logged step: (Q, S) best-so-far r
    seconds: float = 0.0


def residual(H: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """||H - target||_F / sqrt(D) per batch element. H: (B, J, d), target: (1|B, J, d)."""
    D = H[0].numel()
    return (H - target).flatten(1).norm(dim=1) / math.sqrt(D)


def make_starts(u: torch.Tensor, cfg: SearchConfig) -> torch.Tensor:
    """(S, J, d_e): start 0 = u, then n_random_starts seeded N(0, I) draws."""
    gen = torch.Generator().manual_seed(cfg.start_seed)
    rand = torch.randn(cfg.n_random_starts, *u.shape, generator=gen)   # CPU: same starts on every device
    return torch.cat([u[None], rand.to(u.device, u.dtype)], dim=0)


def double_observer(obs):
    """A float64 copy of the observer (ELF only; prompt codes C are passed in)."""
    o = copy.copy(obs)
    o.elf = copy.deepcopy(obs.elf).double()
    # Upstream TimestepEmbedder.timestep_embedding always returns float32 (layers.py).
    # Shadow the static method on the copies only, casting its output to the input dtype.
    # At t = 0 the sinusoid is exactly [1..1, 0..0]; the self-cond CFG scale (w = 1) gets
    # float32 cos/sin, but the prefix rows are identical for p and q, so the check holds.
    for emb in (o.elf.t_embedder, o.elf.self_cond_cfg_embedder):
        base = type(emb).timestep_embedding
        emb.timestep_embedding = lambda t, dim, max_period=10000, base=base: base(t, dim, max_period).to(t.dtype)
    return o


def search(obs, C_p: torch.Tensor, u: torch.Tensor, C_qs: torch.Tensor, layer: int,
           cfg: SearchConfig, obs64=None, verbose: bool = True) -> SearchResult:
    """C_p: (P, d_e), u: (J, d_e), C_qs: (Q, P, d_e)."""
    t0 = time.time()
    Q, S = C_qs.shape[0], cfg.n_random_starts + 1
    with torch.no_grad():
        target = obs.hidden(C_p[None], u[None], layer)                  # (1, J, 768)
        G = obs.code_matrix().detach()
    D = target[0].numel()
    target_rms = (target.norm() / math.sqrt(D)).item()

    if cfg.param == "code":
        f = lambda C, X: obs.hidden_from_code(C, X, layer)              # noqa: E731
        to_x = lambda V: NOISE_SCALE * V @ G                            # noqa: E731
    elif cfg.param == "noise":
        f = lambda C, X: obs.hidden(C, X, layer)                        # noqa: E731
        to_x = lambda V: V                                              # noqa: E731
    else:
        raise ValueError(cfg.param)

    C = C_qs.repeat_interleave(S, dim=0)                                # (Q*S, P, d_e), q-major
    X = to_x(make_starts(u, cfg)).repeat(Q, 1, 1).clone().requires_grad_(True)
    best = torch.full((Q * S,), float("inf"), device=X.device)
    best_X = X.detach().clone()
    init, curve_steps, curve = None, [], []

    def track(rd):
        nonlocal best, init
        if init is None:
            init = rd.clone()
        improved = rd < best
        best = torch.where(improved, rd, best)
        best_X[improved] = X.detach()[improved]

    def log(step, tag):
        curve_steps.append(step)
        curve.append(best.view(Q, S).clone())
        if verbose:
            b = best.view(Q, S).min(1).values
            print(f"  l={layer:2d} {tag} {step:4d}  best r over starts, per q: median {b.median():.4e}  "
                  f"min {b.min():.4e}  max {b.max():.4e}  ({time.time() - t0:.0f}s)", flush=True)

    # Phase 1: Adam
    opt = torch.optim.Adam([X], lr=cfg.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(cfg.steps, 1),
                                                       eta_min=cfg.lr * cfg.lr_final_frac)
    for step in range(cfg.steps + 1):
        r = residual(f(C, X), target)                                   # (Q*S,)
        rd = r.detach()
        track(rd)
        if step % cfg.log_every == 0 or step == cfg.steps:
            log(step, "adam ")
        if step == cfg.steps:
            break
        opt.zero_grad(set_to_none=True)
        r.sum().backward()
        opt.step()
        sched.step()

    # Phase 2: L-BFGS
    done = 0
    while done < cfg.lbfgs_iters:
        n_it = min(cfg.lbfgs_chunk, cfg.lbfgs_iters - done)
        with torch.no_grad():
            floor = (cfg.lbfgs_weight_floor * target_rms) ** 2
            w = 1.0 / residual(f(C, X), target).square().clamp_min(floor)
        lb = torch.optim.LBFGS([X], lr=1.0, max_iter=n_it, history_size=n_it,
                               line_search_fn="strong_wolfe", tolerance_grad=0.0, tolerance_change=0.0)

        def closure():
            lb.zero_grad(set_to_none=True)
            r = residual(f(C, X), target)
            track(r.detach())
            loss = (w * r.square()).sum()
            loss.backward()
            return loss

        lb.step(closure)
        done += n_it
        with torch.no_grad():
            rd = residual(f(C, X), target)
            track(rd)
        log(cfg.steps + done, "lbfgs")

    # Best start per q, back to noise space, and an independent recheck in v-space.
    best_qs = best.view(Q, S)
    arg = best_qs.argmin(1)
    bx = best_X.view(Q, S, *best_X.shape[1:])[torch.arange(Q, device=arg.device), arg]
    # bv is kept in float64: for the direct model the min-norm v can be large (G is
    # ill-conditioned), and rounding it to float32 alone moves H by ~1e-4.
    if cfg.param == "code":   # min-norm v with sigma v G = k; G formed and inverted in float64
        G64 = obs.code_matrix(torch.float64).detach()
        bv = bx.double() @ torch.linalg.pinv(NOISE_SCALE * G64)
    else:
        bv = bx.double()
    with torch.no_grad():
        verified = residual(obs.hidden(C_qs, bv.float(), layer), target)
        if obs64 is None:
            verified64 = torch.full((Q,), float("nan"))
        else:
            t64 = obs64.hidden(C_p[None].double(), u[None].double(), layer)
            verified64 = residual(obs64.hidden(C_qs.double(), bv, layer), t64).float()
    norm = math.sqrt(u.numel())
    return SearchResult(   # all tensors on the CPU, so results load anywhere
        layer=layer, D=D, target_rms=target_rms,
        init_residual=init.view(Q, S).cpu(), best_residual=best_qs.cpu(), final_residual=rd.view(Q, S).cpu(),
        best_v=bv.cpu(), best_v_rms=(bv.flatten(1).norm(dim=1) / norm).float().cpu(),
        best_v_dist_u=((bv - u.double()).flatten(1).norm(dim=1) / norm).float().cpu(),
        verified=verified.cpu(), verified64=verified64.cpu(),
        curve_steps=curve_steps, curve=[c.cpu() for c in curve], seconds=time.time() - t0,
    )

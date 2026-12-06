"""One (model, prompt, layer) of the many-prompt experiment.

For the observed prompt p with noise u and every candidate q (the swaps, plus the
control q = p as the last one), minimize

    r(q, v) = ||H_p^l(theta, u) - H_q^l(theta, v)||_F / sqrt(D)

over the noise code k = sigma v G (cps/elf.py; same minimum as over v) with
Levenberg-Marquardt (cps/lm.py) from 1 + n_random_starts starts (start 0: v = u, then
seeded N(0, I) draws mapped to codes). The (q, start) problems are solved in chunks of
`chunk` (GPU memory); problems are independent, so chunking does not change results.

Per q we keep the best start (for the control: the best *random* start, since v = u
solves it trivially), recover the minimum-norm noise v (float64), recompute r from v in
the float32 and float64 models, and run the local-minimum check at the best point.
"""

from dataclasses import dataclass, field
import math
import time

import torch

from cps.elf import NOISE_SCALE
from cps.lm import LMConfig, lm_solve, local_min_check
from cps.search import residual


@dataclass
class ManyConfig:
    n_random_starts: int = 3
    start_seed: int = 1000
    chunk: int = 32               # (q, start) problems per LM batch
    check_chunk: int = 16         # problems per local-minimum-check batch (double backward)
    lm: LMConfig = field(default_factory=LMConfig)


def _chunks(n, size):
    for a in range(0, n, size):
        yield torch.arange(a, min(a + size, n))


def search_layer(obs, obs64, C_p, u, C_qs, layer, cfg: ManyConfig, log=print) -> dict:
    """C_p: (P, d_e), u: (J, d_e), C_qs: (Q, P, d_e); the last q must be the control q = p."""
    t0 = time.time()
    dev = C_p.device
    Q, S = C_qs.shape[0], cfg.n_random_starts + 1
    with torch.no_grad():
        target = obs.hidden(C_p[None], u[None], layer)
        G = obs.code_matrix().detach()
        G64 = obs.code_matrix(torch.float64).detach()
    D = target[0].numel()
    rms = (target.norm() / math.sqrt(D)).item()

    gen = torch.Generator().manual_seed(cfg.start_seed)
    V0 = torch.cat([u[None].cpu(), torch.randn(cfg.n_random_starts, *u.shape, generator=gen)]).to(dev)
    X0 = (NOISE_SCALE * V0 @ G).repeat(Q, 1, 1)                         # (Q*S, J, d_k), q-major
    qidx = torch.arange(Q, device=dev).repeat_interleave(S)

    X = torch.empty_like(X0)
    r_init = torch.empty(Q * S, device=dev)
    r_final = torch.empty(Q * S, device=dev)
    iters = torch.empty(Q * S, dtype=torch.long, device=dev)
    reasons = [""] * (Q * S)
    for pid in _chunks(Q * S, cfg.chunk):
        pid = pid.to(dev)
        Cc = C_qs[qidx[pid]]

        def F_of(idx, Cc=Cc):
            return lambda Xs: obs.hidden_from_code(Cc[idx], Xs, layer) - target

        with torch.no_grad():
            r_init[pid] = residual(obs.hidden_from_code(Cc, X0[pid], layer), target)
        Xc, info = lm_solve(F_of, X0[pid], D, rms, cfg.lm)
        X[pid], r_final[pid], iters[pid] = Xc, info["r_final"], info["iters"]
        for j, k in enumerate(pid.tolist()):
            reasons[k] = info["reason"][j]
        log(f"    l={layer:2d} problems {pid[0].item():4d}-{pid[-1].item():4d}: r/rms median "
            f"{(info['r_final'] / rms).median():.3e}  iters median {info['iters'].float().median():.0f}  "
            f"({time.time() - t0:.0f}s)")

    rq = r_final.view(Q, S)
    sel = rq.argmin(1)
    sel[-1] = rq[-1, 1:].argmin() + 1                                    # control: random starts only
    flat = torch.arange(Q, device=dev) * S + sel
    bx = X[flat]
    bv = bx.double() @ torch.linalg.pinv(NOISE_SCALE * G64)              # min-norm noise per q

    verified = torch.empty(Q, device=dev)
    verified64 = torch.empty(Q, device=dev, dtype=torch.float64)
    with torch.no_grad():
        t64 = obs64.hidden(C_p[None].double(), u[None].double(), layer)
        for c in _chunks(Q, cfg.chunk):
            c = c.to(dev)
            verified[c] = residual(obs.hidden(C_qs[c], bv[c].float(), layer), target)
            verified64[c] = residual(obs64.hidden(C_qs[c].double(), bv[c], layer), t64)

    checks = {}
    for c in _chunks(Q, cfg.check_chunk):
        c = c.to(dev)
        F = (lambda Cc: (lambda Xs: obs.hidden_from_code(Cc, Xs, layer) - target))(C_qs[c])
        out = local_min_check(F, bx[c], cfg.lm, seed=cfg.start_seed + int(c[0]))
        for k, v in out.items():
            checks.setdefault(k, []).append(v)
    checks = {k: torch.cat(v).cpu() for k, v in checks.items()}

    norm = math.sqrt(u.numel())
    return {
        "layer": layer, "D": D, "target_rms": rms, "Q": Q, "S": S,
        "r_init": r_init.view(Q, S).cpu(), "r_final": rq.cpu(), "iters": iters.view(Q, S).cpu(),
        "reason": [reasons[k * S:(k + 1) * S] for k in range(Q)], "selected": sel.cpu(),
        "r_best": rq.gather(1, sel[:, None])[:, 0].cpu(),
        "verified": verified.cpu(), "verified64": verified64.float().cpu(),
        "v_rms": (bnorm64(bv) / norm).float().cpu(), "v_dist_u": (bnorm64(bv - u.double()) / norm).float().cpu(),
        "best_v": bv.float().cpu(), "checks": checks, "seconds": time.time() - t0,
    }


def bnorm64(a):
    return a.flatten(1).norm(dim=1)

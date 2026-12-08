"""Levenberg-Marquardt for batched nonlinear least squares, and a local-minimum check.

Each batch element b is an independent problem

    min_x f_b(x) = 1/2 ||F_b(x)||^2,     F_b(x) = H(C_b, x) - T   (flattened: D residuals)

LM step (Levenberg damping, matrix-free):

    (J^T J + lambda I) delta = -J^T F          solved by conjugate gradient (CG)

with J v from forward-mode AD (dual tensors) and J^T w from reverse mode on a retained
graph, so J (D x dim x) is never formed. A step is accepted iff f decreases; lambda is
adapted per problem with Nielsen's rule from the gain ratio
rho = (f - f_new) / (predicted decrease of the quadratic model).

Early stopping, per problem (it then leaves the active batch):
  * "floor":     r / RMS(T) < r_floor (float32 resolution: an exact collision)
  * "converged": r decreased by less than ftol (relative) over the last `patience`
                 accepted steps
  * "stalled":   lambda grew by lambda_max over its initial value (no descent step found)
  * "max_iters"

Local-minimum check at a final point (no proof of global optimality):
  * stationarity  s = ||J^T F|| / (sigma_max(J) ||F||) in [0, 1]: the cosine between the
    residual and its best first-order correction; 0 at a stationary point. sigma_max(J)
    from power iteration on J^T J.
  * curvature: k-step Lanczos (full reorthogonalization) on the full Hessian of f
    (Hessian-vector products by double backward). Ritz values lie inside the spectrum,
    so a clearly negative smallest Ritz value proves a descent direction (not a local
    minimum); a positive one means no negative curvature was found in a k-dim Krylov
    subspace (supporting, not proving, a local minimum). Reported as
    hess_min_rel = ritz_min / ritz_max.

Forward-mode AD and double backward go through PyTorch's "math" attention: the fused
kernels behind F.scaled_dot_product_attention implement neither.
"""

from contextlib import contextmanager
from dataclasses import dataclass
import math

import torch
import torch.autograd.forward_ad as fwAD


@contextmanager
def math_attention():
    from torch.nn.attention import SDPBackend, sdpa_kernel
    with sdpa_kernel(SDPBackend.MATH):
        yield


def bdot(a, b):
    return (a * b).flatten(1).sum(1)


def bnorm(a):
    return a.flatten(1).norm(dim=1)


def bcol(s, like):
    return s.view(-1, *([1] * (like.dim() - 1)))


@dataclass
class LMConfig:
    adam_steps: int = 50          # short Adam warm-up from far-away starts (0 = none)
    adam_lr: float = 0.1
    max_iters: int = 80           # LM iterations
    cg_iters: int = 20            # CG iterations per LM step (inexact Newton)
    cg_tol: float = 1e-2          # CG stops at ||residual|| <= cg_tol ||J^T F||
    lambda_init: float = 1e-3     # lambda_0 = lambda_init * (g^T J^T J g) / (g^T g)
    lambda_max: float = 1e10      # stop ("stalled") when lambda > lambda_max * lambda_0
    patience: int = 4
    ftol: float = 1e-3
    r_floor: float = 3e-7         # relative to RMS(T)
    check_power: int = 10
    check_lanczos: int = 20


def jvp(F, X, V):
    """J V for every problem: forward-mode AD through F at X."""
    with math_attention(), fwAD.dual_level():
        out = F(fwAD.make_dual(X.detach(), V))
        return fwAD.unpack_dual(out).tangent


def linearize(F, X):
    """F(X) and a function W -> J^T W (reverse mode on a retained graph)."""
    Xg = X.detach().requires_grad_(True)
    with torch.enable_grad(), math_attention():
        R = F(Xg)

    def jt(W):
        return torch.autograd.grad(R, Xg, W, retain_graph=True)[0]

    return R.detach(), jt


def cg(A, b, iters, tol):
    """Batched CG for A x = b (A symmetric positive definite per problem).
    Returns x and the residual b - A x."""
    x = torch.zeros_like(b)
    r = b.clone()
    p = r.clone()
    rs = bdot(r, r)
    bn = rs.sqrt()
    done = bn == 0
    for _ in range(iters):
        Ap = A(p)
        pAp = bdot(p, Ap)
        ok = (~done) & (pAp > 0)
        alpha = torch.where(ok, rs / pAp.clamp_min(1e-300), torch.zeros_like(rs))
        x = x + bcol(alpha, p) * p
        r = r - bcol(alpha, p) * Ap
        rs_new = bdot(r, r)
        done = done | ~ok | (rs_new.sqrt() <= tol * bn)
        if bool(done.all()):
            break
        beta = torch.where(done, torch.zeros_like(rs), rs_new / rs.clamp_min(1e-300))
        p = r + bcol(beta, p) * p
        rs = rs_new
    return x, r


def adam_warmup(F, X, D, steps, lr):
    if steps <= 0:
        return X
    Xp = X.detach().clone().requires_grad_(True)
    opt = torch.optim.Adam([Xp], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)
    for _ in range(steps):
        with torch.enable_grad():
            loss = (bnorm(F(Xp)) / math.sqrt(D)).sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
        opt.step()
        sched.step()
    return Xp.detach()


def lm_solve(F_of, X0, D, rms, cfg: LMConfig, warm=None):
    """F_of(idx) -> residual function of the problems idx (LongTensor). X0: (B, ...) starts.
    warm: optional (B,) bool mask of the problems that get the Adam warm-up (default: all).
    Adam's step is ~lr per coordinate whatever the gradient's size, so it moves a start that
    is already at (or next to) a solution away from it.
    Returns the final X (best point: LM only accepts decreases) and per-problem info."""
    dev, B = X0.device, X0.shape[0]
    all_idx = torch.arange(B, device=dev)
    if warm is None:
        X = adam_warmup(F_of(all_idx), X0, D, cfg.adam_steps, cfg.adam_lr)
    else:
        X = X0.clone()
        widx = warm.nonzero().squeeze(1)
        if widx.numel():
            X[widx] = adam_warmup(F_of(widx), X0[widx], D, cfg.adam_steps, cfg.adam_lr)

    lam = torch.zeros(B, device=dev, dtype=X.dtype)
    lam0 = torch.zeros_like(lam)
    nu = torch.full_like(lam, 2.0)
    f_cur = torch.full_like(lam, float("inf"))
    hist = torch.full((B, cfg.patience + 1), float("inf"), device=dev, dtype=X.dtype)
    n_acc = torch.zeros(B, dtype=torch.long, device=dev)
    iters = torch.zeros(B, dtype=torch.long, device=dev)
    active = torch.ones(B, dtype=torch.bool, device=dev)
    reason = ["max_iters"] * B
    r_start = None

    for it in range(cfg.max_iters):
        idx = active.nonzero().squeeze(1)
        if idx.numel() == 0:
            break
        F = F_of(idx)
        Xa = X[idx]
        R, jt = linearize(F, Xa)
        f = 0.5 * bnorm(R) ** 2
        g = jt(R)
        if it == 0:
            r_start = (f * 2).sqrt() / math.sqrt(D)
            Jg = jvp(F, Xa, g)
            lam0[idx] = cfg.lambda_init * (bdot(Jg, Jg) / bdot(g, g).clamp_min(1e-30)).clamp_min(1e-12)
            lam[idx] = lam0[idx]
            hist[idx, -1] = r_start                     # it == 0: idx = all problems
        la = lam[idx]

        def A(V):
            return jt(jvp(F, Xa, V)) + bcol(la, V) * V

        delta, res = cg(A, -g, cfg.cg_iters, cfg.cg_tol)
        pred = -0.5 * bdot(g, delta) + 0.5 * bdot(delta, res) + 0.5 * la * bdot(delta, delta)
        with torch.no_grad(), math_attention():
            fn = 0.5 * bnorm(F(Xa + delta)) ** 2
        rho = (f - fn) / pred.clamp_min(1e-30)
        acc = fn < f
        iters[idx] += 1

        acc_idx = idx[acc]
        X[acc_idx] = (Xa + delta)[acc]
        f_new = torch.where(acc, fn, f)
        f_cur[idx] = f_new
        lam[idx] = torch.where(acc, la * torch.clamp(1 - (2 * rho - 1) ** 3, min=1 / 3), la * nu[idx])
        nu[idx] = torch.where(acc, torch.full_like(la, 2.0), nu[idx] * 2)

        r_new = (2 * f_new).sqrt() / math.sqrt(D)
        hist[acc_idx] = torch.cat([hist[acc_idx, 1:], r_new[acc, None]], dim=1)
        n_acc[acc_idx] += 1

        floor = r_new / rms < cfg.r_floor
        rel_dec = (hist[idx, 0] - hist[idx, -1]) / hist[idx, 0]
        conv = (n_acc[idx] >= cfg.patience) & (rel_dec < cfg.ftol)
        stall = lam[idx] > cfg.lambda_max * lam0[idx]
        for j, (a, b, c) in enumerate(zip(floor.tolist(), conv.tolist(), stall.tolist())):
            if a or b or c:
                k = idx[j].item()
                reason[k] = "floor" if a else ("converged" if b else "stalled")
                active[k] = False

    with torch.no_grad(), math_attention():
        r_final = bnorm(F_of(all_idx)(X)) / math.sqrt(D)
    return X, {"r_final": r_final, "iters": iters, "reason": reason, "lambda": lam}


def lanczos_ritz(matvec, like, k, gen):
    """k-step Lanczos with full reorthogonalization, batched. Returns Ritz values (B, k)."""
    q = torch.randn(like.shape, generator=gen, device=like.device, dtype=like.dtype)
    q = q / bcol(bnorm(q), q)
    Q, alphas, betas = [q], [], []
    for j in range(k):
        w = matvec(Q[-1])
        a = bdot(w, Q[-1])
        alphas.append(a)
        for qi in Q:                                    # full reorthogonalization (twice is enough)
            w = w - bcol(bdot(w, qi), w) * qi
        for qi in Q:
            w = w - bcol(bdot(w, qi), w) * qi
        b = bnorm(w)
        betas.append(b)
        if j < k - 1:
            Q.append(w / bcol(b.clamp_min(1e-30), w))
    al = torch.stack(alphas, 1).double()
    be = torch.stack(betas[:-1], 1).double()
    T = torch.diag_embed(al) + torch.diag_embed(be, 1) + torch.diag_embed(be, -1)
    return torch.linalg.eigvalsh(T)


def local_min_check(F, X, cfg: LMConfig, seed=0):
    """Stationarity and curvature at X (see module docstring). Per problem."""
    gen = torch.Generator(device=X.device).manual_seed(seed)
    R, jt = linearize(F, X)
    g = jt(R)
    v = torch.randn(X.shape, generator=gen, device=X.device, dtype=X.dtype)
    v = v / bcol(bnorm(v), v)
    s2 = torch.ones(X.shape[0], device=X.device, dtype=X.dtype)
    for _ in range(cfg.check_power):
        w = jt(jvp(F, X, v))
        s2 = bnorm(w)                                   # -> sigma_max(J)^2
        v = w / bcol(s2.clamp_min(1e-30), w)
    stationarity = bnorm(g) / (s2.sqrt() * bnorm(R)).clamp_min(1e-30)

    Xg = X.detach().requires_grad_(True)
    with torch.enable_grad(), math_attention():
        f = 0.5 * F(Xg).pow(2).flatten(1).sum(1)
        grad = torch.autograd.grad(f.sum(), Xg, create_graph=True)[0]

    def hvp(V):
        with torch.enable_grad():
            return torch.autograd.grad(grad, Xg, V, retain_graph=True)[0]

    ritz = lanczos_ritz(hvp, X, cfg.check_lanczos, gen)
    rmin, rmax = ritz[:, 0], ritz[:, -1]
    return {"stationarity": stationarity.detach(), "sigma_max_J": s2.sqrt().detach(),
            "ritz_min": rmin.float(), "ritz_max": rmax.float(),
            "hess_min_rel": (rmin / rmax.abs().clamp_min(1e-300)).float()}

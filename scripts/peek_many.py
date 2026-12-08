"""Quick look at the (possibly partial) results of ONE model of the many-prompt experiment,
read directly from <out>/<model>/p<NN>/layer_<LL>.pt. Missing results are shown as gaps.

    .venv/bin/python scripts/peek_many.py results/many bn767-random

Writes <out>/peek_<model>.png and prints a per-layer table. Values are r_best / RMS(H_p^l);
"collision" means r/RMS < 1e-5 (same thresholds as scripts/collect_many.py).
"""

import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
from matplotlib.colors import LogNorm   # noqa: E402
import numpy as np   # noqa: E402
import torch   # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.collect_many import COLLISION, NEG_CURV, STATIONARY   # noqa: E402
from scripts.report_many import AQUA, BLUE, INK, INK2, ORANGE, TITLES, style   # noqa: E402


def load(mdir, n_prompts, n_layers):
    """cells[(prompt, layer)] = dict of numpy arrays over swaps (control removed) + control value."""
    cells, P = {}, {}
    for pi in range(n_prompts):
        for layer in range(n_layers):
            f = mdir / f"p{pi:02d}" / f"layer_{layer:02d}.pt"
            if not f.exists():
                continue
            d = torch.load(f, map_location="cpu", weights_only=False)
            r, rms = d["result"], d["result"]["target_rms"]
            kind = np.array([lab["kind"] for lab in d["labels"]])
            sw = kind != "control"
            cells[pi, layer] = {
                "best": r["r_best"].numpy()[sw] / rms,
                "at_u": r["r_init"][:, 0].numpy()[sw] / rms,
                "control": float(r["r_best"].numpy()[~sw].max() / rms),
                "kind": kind[sw],
                "stat": r["checks"]["stationarity"].numpy()[sw],
                "hess": r["checks"]["hess_min_rel"].numpy()[sw],
                "seconds": r["seconds"],
            }
            P[pi] = d["P"]
    return cells, P


def grid(cells, n_prompts, n_layers, fn):
    g = np.full((n_prompts, n_layers), np.nan)
    for (pi, layer), c in cells.items():
        g[pi, layer] = fn(c)
    return g


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    ap.add_argument("model")
    ap.add_argument("--n-prompts", type=int, default=20)
    ap.add_argument("--layers", type=int, default=13)
    args = ap.parse_args()
    mdir = args.out / args.model
    cells, P = load(mdir, args.n_prompts, args.layers)
    if not cells:
        raise SystemExit(f"no results under {mdir}")
    NP, NL = args.n_prompts, args.layers
    n_done = len(cells)
    print(f"{args.model}: {n_done}/{NP * NL} (prompt, layer) results, "
          f"prompts with all layers: {sum(all((p, l) in cells for l in range(NL)) for p in range(NP))}/{NP}")

    # ---- per-layer table over all finished prompts
    print(f"\n{'layer':>5} {'prompts':>7} {'swaps':>6} {'v=u med':>9} {'best med':>9} {'[10%,':>9} {'90%]':>9} "
          f"{'collis.':>7} {'nn coll':>7} {'rnd coll':>8} {'ctrl max':>9} {'stat.':>6} {'neg.curv':>8} {'s/layer':>7}")
    for layer in range(NL):
        cs = [c for (p, l), c in cells.items() if l == layer]
        if not cs:
            print(f"{layer:>5}  (none)")
            continue
        best = np.concatenate([c["best"] for c in cs])
        kind = np.concatenate([c["kind"] for c in cs])
        at_u = np.concatenate([c["at_u"] for c in cs])
        stat = np.concatenate([c["stat"] for c in cs])
        hess = np.concatenate([c["hess"] for c in cs])
        coll = best < COLLISION
        print(f"{layer:>5} {len(cs):>7} {len(best):>6} {np.median(at_u):>9.2e} {np.median(best):>9.2e} "
              f"{np.quantile(best, .1):>9.1e} {np.quantile(best, .9):>9.1e} {100 * coll.mean():>6.0f}% "
              f"{100 * coll[kind == 'nn'].mean():>6.0f}% {100 * coll[kind == 'random'].mean():>7.0f}% "
              f"{max(c['control'] for c in cs):>9.1e} {100 * (stat < STATIONARY).mean():>5.0f}% "
              f"{100 * (hess < NEG_CURV).mean():>7.0f}% {np.median([c['seconds'] for c in cs]):>7.0f}")

    # ---- figure
    med = grid(cells, NP, NL, lambda c: np.median(c["best"]))
    col = grid(cells, NP, NL, lambda c: 100 * (c["best"] < COLLISION).mean())
    ylabels = [f"p{p:02d}" + (f" (P={P[p]})" if p in P else "") for p in range(NP)]

    fig = plt.figure(figsize=(15, 9.5))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1], hspace=0.38, wspace=0.28)
    for k, (g, title, kw, fmt) in enumerate([
        (med, "median best r ÷ RMS per prompt (blank = not done yet)",
         dict(cmap="Blues", norm=LogNorm(vmin=max(np.nanmin(med), 1e-8), vmax=np.nanmax(med))), "{:.0e}"),
        (col, f"% of swaps with a collision (r/RMS < {COLLISION:g})",
         dict(cmap="Blues", vmin=0, vmax=100), "{:.0f}"),
    ]):
        ax = fig.add_subplot(gs[0, k])
        ax.set_facecolor("#f3f3f3")
        im = ax.imshow(np.ma.masked_invalid(g), aspect="auto", interpolation="nearest", **kw)
        for (pi, layer) in cells:
            v = g[pi, layer]
            dark = im.norm(v) > 0.55
            ax.text(layer, pi, fmt.format(v), ha="center", va="center", fontsize=6,
                    color="white" if dark else INK)
        ax.set_xticks(range(NL))
        ax.set_yticks(range(NP), ylabels, fontsize=7)
        ax.set_xlabel("layer l", color=INK2)
        ax.set_title(title, color=INK, fontsize=10, loc="left")
        ax.tick_params(colors=INK2, length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)

    # per-layer distribution of best r over all finished swaps
    ax = fig.add_subplot(gs[1, 0])
    rng = np.random.default_rng(0)
    n_swaps = sum(len(c["best"]) for c in cells.values())
    for layer in range(NL):
        cs = [c for (p, l), c in cells.items() if l == layer]
        if not cs:
            continue
        for kind, color, dx in [("nn", BLUE, -0.17), ("random", AQUA, 0.17)]:
            y = np.concatenate([c["best"][c["kind"] == kind] for c in cs])
            few = n_swaps < 200                                  # small runs: bigger, opaque dots
            ax.scatter(layer + dx + rng.uniform(-0.12, 0.12, len(y)), np.maximum(y, 1e-9), s=14 if few else 3,
                       alpha=0.85 if few else 0.25,
                       color=color, lw=0, label=f"{'nearest-neighbour' if kind == 'nn' else 'random'} swaps"
                       if layer == min(l for _, l in cells) else None)
        ax.plot(layer, max(c["control"] for c in cs), marker="D", ms=6, color=ORANGE, ls="none",
                label="control q = p (max)" if layer == min(l for _, l in cells) else None)
    ax.axhline(COLLISION, color=INK2, lw=1, ls=":")
    ax.text(NL - 0.5, COLLISION, " collision", color=INK2, fontsize=8, va="bottom", ha="right")
    ax.set_yscale("log")
    ax.set_xticks(range(NL))
    ax.set_xlabel("layer l", color=INK2)
    ax.set_ylabel("best r ÷ RMS (each dot = one swap)", color=INK2)
    ax.set_title("all finished swaps, per layer", color=INK, fontsize=10, loc="left")
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], color=BLUE, marker="o", ls="none", ms=5, label="nearest-neighbour swaps"),
                       Line2D([], [], color=AQUA, marker="o", ls="none", ms=5, label="random swaps"),
                       Line2D([], [], color=ORANGE, marker="D", ls="none", ms=6, label="control q = p (max)")],
              frameon=False, fontsize=8, loc="lower left")
    style(ax)

    # median best r vs prompt length, one line per layer group
    ax = fig.add_subplot(gs[1, 1])
    groups = [("layers 1-4", range(1, 5), BLUE), ("layers 5-8", range(5, 9), AQUA),
              ("layers 9-12", range(9, 13), ORANGE)]
    for name, ls, color in groups:
        xs, ys = [], []
        for p in sorted(P):
            v = [med[p, l] for l in ls if l < NL]
            if v and not np.isnan(v).any():          # only prompts with every layer of the group
                xs.append(P[p])
                ys.append(np.median(v))
        if xs:
            ax.plot(xs, ys, color=color, lw=2, marker="o", ms=5, label=name)
    ax.set_yscale("log")
    ax.set_xlabel("prompt length P (tokens)", color=INK2)
    ax.set_ylabel("median best r ÷ RMS", color=INK2)
    ax.set_title("residual vs prompt length (median over the layer group;\nonly prompts with all its layers)", color=INK, fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=8)
    style(ax)

    fig.suptitle(f"{TITLES.get(args.model, args.model)} — partial: {n_done}/{NP * NL} (prompt, layer) results",
                 color=INK, fontsize=12, x=0.01, ha="left")
    path = args.out / f"peek_{args.model}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"\nfigure: {path}")


if __name__ == "__main__":
    main()

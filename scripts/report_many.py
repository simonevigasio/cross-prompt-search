"""Figures and a markdown table from <out>/summary.json (scripts/collect_many.py).

    .venv/bin/python scripts/report_many.py results/many
"""

import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402

# Reference categorical palette (light mode), fixed per entity, never by rank.
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
MODEL_ORDER = ["deen", "xsum", "elfb-random", "bn767-random", "direct-random", "cola-dlm", "pixart-alpha", "plaid"]
MODEL_COLOR = {"deen": BLUE, "xsum": "#0a4f9e", "elfb-random": ORANGE, "bn767-random": AQUA, "direct-random": YELLOW,
               "cola-dlm": "#8f5bd8", "pixart-alpha": "#d94f8a", "plaid": "#6b7a8f"}
TITLES = {"deen": "De-En checkpoint (trained)", "xsum": "XSum checkpoint (trained, n = 1088)", "elfb-random": "ELF-B random (T5-small, bottleneck 128)",
          "bn767-random": "ELF-B random (T5-base, bottleneck 767)",
          "direct-random": "ELF-B random (T5-base, no bottleneck)",
          "cola-dlm": "Cola DLM (trained; noise k = 16 per row, width 2048)",
          "pixart-alpha": "PixArt-α XL-2 512 (trained; cross-attention, k = 16, width 1152)",
          "plaid": "Plaid 1B (trained; prompt in context, k = 16, width 2048)"}


def style(ax):
    ax.grid(True, which="major", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#bbbbbb")
    ax.tick_params(colors=INK2)


def layer_ticks(ax, layers):
    top = max(layers)
    ax.set_xticks(range(0, top + 1, max(1, round(top / 6))))


def models_of(summary):
    return [m for m in MODEL_ORDER if m in summary["models"]] + \
           [m for m in summary["models"] if m not in MODEL_ORDER]


def fig_residual(summary, path):
    ms = models_of(summary)
    fig, axes = plt.subplots(1, len(ms), figsize=(4.6 * len(ms), 4.2), sharey=True, squeeze=False)
    for ax, m in zip(axes[0], ms):
        L = summary["models"][m]
        x = [r["layer"] for r in L]
        ax.fill_between(x, [r["all"]["q10"] for r in L], [r["all"]["q90"] for r in L], color=BLUE, alpha=0.15,
                        lw=0, label="swaps, 10-90% range")
        ax.plot(x, [r["at_u_median"] for r in L], color=AQUA, lw=2, ls="--", marker="s", ms=4,
                label="no search: v = u (median)")
        ax.plot(x, [r["all"]["median"] for r in L], color=BLUE, lw=2, marker="o", ms=5,
                label="best v, swaps (median)")
        ax.plot(x, [r["control_median"] for r in L], color=ORANGE, lw=2, marker="D", ms=4,
                label="control q = p, random starts (median)")
        ax.set_yscale("log")
        layer_ticks(ax, x)
        ax.set_xlabel("layer l", color=INK2)
        n = max(r["n_prompts"] for r in L)
        ax.set_title(f"{TITLES.get(m, m)}\n{n} prompts x {L[-1]['n_swaps'] // max(n, 1)} swaps",
                     color=INK, fontsize=10, loc="left")
        style(ax)
    axes[0][0].set_ylabel(r"$\|H_p^l(u)-H_q^l(v)\|_F/\sqrt{D}$  ÷  RMS$(H_p^l)$", color=INK2)
    h, lab = axes[0][0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=4, frameon=False, fontsize=9, labelcolor=INK)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def fig_collisions(summary, path):
    ms = models_of(summary)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0), squeeze=False)
    a, b = axes[0]
    for m in ms:
        L = summary["models"][m]
        x = [r["layer"] for r in L]
        a.plot(x, [100 * r["all"]["collision_frac"] for r in L], color=MODEL_COLOR.get(m, INK2), lw=2,
               marker="o", ms=4, label=TITLES.get(m, m))
        y = [None if r["local_min_frac_of_nonzero"] is None else 100 * r["local_min_frac_of_nonzero"] for r in L]
        b.plot(x, y, color=MODEL_COLOR.get(m, INK2), lw=2, marker="o", ms=4, label=TITLES.get(m, m))
    thr = summary["thresholds"]
    a.set_title(f"swaps with an exact collision (r/RMS < {thr['collision']:g})", color=INK, fontsize=10, loc="left")
    b.set_title("non-colliding swaps whose best point passes the local-minimum check\n"
                f"(stationarity < {thr['stationary']:g}, no negative curvature found)",
                color=INK, fontsize=10, loc="left")
    for ax in (a, b):
        ax.set_ylim(-3, 103)
        ax.set_ylabel("% of swaps", color=INK2)
        ax.set_xlabel("layer l", color=INK2)
        layer_ticks(ax, [r["layer"] for m in ms for r in summary["models"][m]])
        style(ax)
    h, lab = a.get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=4, frameon=False, fontsize=9, labelcolor=INK)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def fig_kinds(summary, path):
    ms = models_of(summary)
    fig, axes = plt.subplots(1, len(ms), figsize=(4.6 * len(ms), 3.8), sharey=True, squeeze=False)
    for ax, m in zip(axes[0], ms):
        L = summary["models"][m]
        x = [r["layer"] for r in L]
        ax.plot(x, [r["nn"]["median"] for r in L], color=BLUE, lw=2, marker="o", ms=4,
                label="nearest-neighbour swaps (median)")
        ax.plot(x, [r["random"]["median"] for r in L], color=AQUA, lw=2, marker="s", ms=4,
                label="random swaps (median)")
        ax.set_yscale("log")
        layer_ticks(ax, x)
        ax.set_xlabel("layer l", color=INK2)
        ax.set_title(TITLES.get(m, m), color=INK, fontsize=10, loc="left")
        style(ax)
    axes[0][0].set_ylabel("best r ÷ RMS$(H_p^l)$", color=INK2)
    h, lab = axes[0][0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=2, frameon=False, fontsize=9, labelcolor=INK)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def table(summary):
    out = []
    for m in models_of(summary):
        split = any(r.get("rows") == "all" for r in summary["models"][m])   # prompt + generated rows
        title = TITLES.get(m, m) + (" — prompt + generated rows" if split else "")
        out += [f"### {title}", "",
                "| layer | prompts | swaps | v=u (median) | best r swaps: median [10%, 90%] | "
                + ("prompt part (median) | generated part (median) | " if split else "") +
                "collisions | "
                "control (median / max) | float64 recheck (median) | noise RMS (median) | stationary | "
                "neg. curvature | local min (of non-colliding) |",
                "|---:" * (14 if split else 12) + "|"]
        for r in summary["models"][m]:
            a = r["all"]
            lm = "–" if r["local_min_frac_of_nonzero"] is None else f"{100 * r['local_min_frac_of_nonzero']:.0f}%"
            out.append(
                f"| {r['layer']} | {r['n_prompts']} | {r['n_swaps']} | {r['at_u_median']:.2e} | "
                f"{a['median']:.2e} [{a['q10']:.1e}, {a['q90']:.1e}] | "
                + (f"{r['prompt_part_median']:.2e} | {r['gen_part_median']:.2e} | " if split else "") +
                f"{100 * a['collision_frac']:.0f}% | "
                f"{r['control_median']:.1e} / {r['control_max']:.1e} | {r['verified64_median']:.2e} | "
                f"{r['v_rms_median']:.2f} | {100 * r['stationary_frac']:.0f}% | "
                f"{100 * r['neg_curvature_frac']:.0f}% | {lm} |")
        out.append("")
    if summary["missing"]:
        out.append(f"**Missing results:** {len(summary['missing'])} (model/prompt/layer), "
                   f"e.g. {', '.join(summary['missing'][:8])}")
    return "\n".join(out)


def main():
    out = Path(sys.argv[1])
    summary = json.loads((out / "summary.json").read_text())
    fig_residual(summary, out / "residual_by_layer.png")
    fig_collisions(summary, out / "collisions_and_local_minima.png")
    fig_kinds(summary, out / "nn_vs_random_swaps.png")
    md = table(summary)
    (out / "table.md").write_text(md)
    print(md)
    print("figures:", *(out / n for n in ["residual_by_layer.png", "collisions_and_local_minima.png",
                                          "nn_vs_random_swaps.png"]))


if __name__ == "__main__":
    main()

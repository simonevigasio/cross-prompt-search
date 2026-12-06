"""Figures and a markdown table from <out>/summary.json (written by scripts/run.py).

    .venv/bin/python scripts/report.py results/main
"""

import json
from pathlib import Path
import statistics
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402

# Categorical slots 1-3 of the reference palette (light mode); validated all-pairs.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
TITLES = {"bottleneck": "ELF-B, T5-small + bottleneck (r=128)", "direct": "ELF-B, T5-base, no bottleneck"}


def rel(x, rec, key):
    return x[key] / rec["target_rms"]


def series(layers):
    out = {"layer": [], "swaps": [], "median": [], "control": [], "at_u": []}
    for rec in layers:
        sw = [x for x in rec["prompts"] if not x["control"]]
        ctl = [x for x in rec["prompts"] if x["control"]]
        out["layer"].append(rec["layer"])
        out["swaps"].append([rel(x, rec, "r_best") for x in sw])
        out["median"].append(statistics.median(out["swaps"][-1]))
        out["control"].append(rel(ctl[0], rec, "r_best") if ctl else None)
        out["at_u"].append(statistics.median(rel(x, rec, "r_at_u") for x in sw))
    return out


def figure(summary, path):
    variants = list(summary["variants"])
    fig, axes = plt.subplots(1, len(variants), figsize=(5.6 * len(variants), 4.2), sharey=True, squeeze=False)
    for ax, v in zip(axes[0], variants):
        s = series(summary["variants"][v]["layers"])
        L = s["layer"]
        for l, ys in zip(L, s["swaps"]):
            ax.scatter([l] * len(ys), ys, s=14, color=BLUE, alpha=0.35, linewidths=0, zorder=2)
        ax.plot(L, s["at_u"], color=AQUA, lw=2, ls="--", marker="s", ms=5, zorder=3,
                label="no search: v = u (median over q)")
        ax.plot(L, s["median"], color=BLUE, lw=2, marker="o", ms=6, zorder=4,
                label="best v, 10 swapped q (median; dots = each q)")
        if any(c is not None for c in s["control"]):
            ax.plot(L, s["control"], color=ORANGE, lw=2, marker="D", ms=5, zorder=4,
                    label="control q = p, random starts (optimizer floor)")
        ax.set_yscale("log")
        ax.set_xticks(L)
        ax.set_xlabel("layer l  (0 = input of block 1)", color=INK2)
        ax.set_title(TITLES.get(v, v), color=INK, fontsize=11, loc="left")
        ax.grid(True, which="major", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color("#bbbbbb")
        ax.tick_params(colors=INK2)
    axes[0][0].set_ylabel(r"$\|H_p^l(u)-H_q^l(v)\|_F/\sqrt{D}$  ÷  RMS$(H_p^l)$", color=INK2)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=9, labelcolor=INK)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(path, dpi=160)
    print("wrote", path)


def table(summary):
    lines = []
    for v, data in summary["variants"].items():
        lines += [f"### {TITLES.get(v, v)}  (P={data['P']}, J={data['J']}, d_e={data['d_e']})", "",
                  "| layer | RMS(H_p) | r at v=u (median) | best r, swaps: min / median / max | "
                  "float64 recheck from v (median) | control q=p | rel. median | rel. control | best-v RMS (median) |",
                  "|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for rec in data["layers"]:
            sw = [x for x in rec["prompts"] if not x["control"]]
            ctl = [x for x in rec["prompts"] if x["control"]]
            b = sorted(x["r_best"] for x in sw)
            med = statistics.median(b)
            c = ctl[0]["r_best"] if ctl else float("nan")
            vr = statistics.median(x["best_v_rms"] for x in sw)
            v64 = statistics.median(x.get("r_verified64", float("nan")) for x in sw)
            lines.append(
                f"| {rec['layer']} | {rec['target_rms']:.3f} | {statistics.median(x['r_at_u'] for x in sw):.2e} | "
                f"{b[0]:.2e} / {med:.2e} / {b[-1]:.2e} | {v64:.2e} | {c:.2e} | {med / rec['target_rms']:.2e} | "
                f"{c / rec['target_rms']:.2e} | {vr:.2f} |")
        lines.append("")
    return "\n".join(lines)


def main():
    out = Path(sys.argv[1])
    summary = json.loads((out / "summary.json").read_text())
    figure(summary, out / "residual_by_layer.png")
    md = table(summary)
    (out / "table.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()

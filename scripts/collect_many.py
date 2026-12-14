"""Merge <out>/<model>/p<NN>/layer_<LL>.pt into
  <out>/rows.csv      one row per (model, prompt, layer, q): every number, for analysis
  <out>/summary.json  per (model, layer): aggregates over all prompts and swaps, plus
                      the list of missing (model, prompt, layer) results

    .venv/bin/python scripts/collect_many.py results/many [--n-prompts 20]

Relative values are divided by RMS(H_p^l) of that prompt and layer.
"Collision": r_best / RMS < COLLISION (float32 floor ~ 1e-7, with margin).
Runs with rows="all" also get the residual split r^2 = r_prompt^2 + r_gen^2 (of the recovered v,
float32), each relative to the same RMS.
"""

import argparse
import csv
import json
from pathlib import Path
import statistics as st

import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def model_layers(name, mdir, default):
    """Layers expected for a model: 0..depth (cps/models.py), or 1..depth when its runs skip
    layer 0 (scripts/run_models.py does by default); ``default`` (0..default-1) if unknown."""
    try:
        from cps.models import get
        depth = get(name).depth
    except Exception:
        return list(range(default))
    first = 0 if any(mdir.glob("p*/layer_00.pt")) else 1
    return list(range(first, depth + 1))

COLLISION = 1e-5
NEG_CURV = -1e-6     # hess_min_rel below this: a descent direction exists (not a local min)
STATIONARY = 1e-3    # stationarity below this: first-order stationary


def q(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, max(0, round(p * (len(xs) - 1))))] if xs else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--n-prompts", type=int, default=20)
    ap.add_argument("--layers", type=int, default=13, help="layers 0..N-1 of models not in cps/models.py")
    args = ap.parse_args()

    rows, missing, meta, expected = [], [], {}, {}
    for mdir in sorted(d for d in args.out.iterdir() if d.is_dir()):
        expected[mdir.name] = model_layers(mdir.name, mdir, args.layers)
        for pi in range(args.n_prompts):
            for layer in expected[mdir.name]:
                f = mdir / f"p{pi:02d}" / f"layer_{layer:02d}.pt"
                if not f.exists():
                    missing.append(f"{mdir.name}/p{pi:02d}/layer_{layer:02d}")
                    continue
                d = torch.load(f, map_location="cpu", weights_only=False)
                meta.setdefault(mdir.name, d["meta"])
                r = d["result"]
                rms = r["target_rms"]
                for i, lab in enumerate(d["labels"]):
                    sel = int(r["selected"][i])
                    rows.append({
                        "model": mdir.name, "prompt": pi, "prompt_row": d["prompt_row"], "P": d["P"], "J": d["J"],
                        "layer": layer, "q": i, **lab, "target_rms": rms,
                        "r_at_u_rel": r["r_init"][i, 0].item() / rms,
                        "r_best_rel": r["r_best"][i].item() / rms,
                        "r_verified64_rel": r["verified64"][i].item() / rms,
                        "r_verified32_rel": r["verified"][i].item() / rms,
                        "r_starts_rel": " ".join(f"{x / rms:.3e}" for x in r["r_final"][i].tolist()),
                        "best_start": sel, "iters": int(r["iters"][i, sel]), "stop": r["reason"][i][sel],
                        "v_rms": r["v_rms"][i].item(), "v_dist_u": r["v_dist_u"][i].item(),
                        "stationarity": r["checks"]["stationarity"][i].item(),
                        "hess_min_rel": r["checks"]["hess_min_rel"][i].item(),
                        "seconds_layer": r["seconds"],
                        "rows": r.get("rows", "generated"),
                        "r_prompt_rel": r["verified_prompt"][i].item() / rms if "verified_prompt" in r else float("nan"),
                        "r_gen_rel": r["verified_gen"][i].item() / rms if "verified_gen" in r else float("nan"),
                    })
    if not rows:
        raise SystemExit(f"no results under {args.out}")
    with open(args.out / "rows.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    agg = {}
    for model in sorted({r["model"] for r in rows}):
        per_layer = []
        for layer in expected[model]:
            R = [r for r in rows if r["model"] == model and r["layer"] == layer]
            if not R:
                continue
            sw = [r for r in R if r["kind"] != "control"]
            ct = [r for r in R if r["kind"] == "control"]
            rec = {"layer": layer, "n_prompts": len({r["prompt"] for r in R}), "n_swaps": len(sw)}
            for name, sub in [("all", sw), ("nn", [r for r in sw if r["kind"] == "nn"]),
                              ("random", [r for r in sw if r["kind"] == "random"])]:
                b = [r["r_best_rel"] for r in sub]
                rec[name] = {"median": q(b, .5), "q10": q(b, .1), "q90": q(b, .9), "min": min(b), "max": max(b),
                             "collision_frac": sum(x < COLLISION for x in b) / len(b)} if b else None
            rec["at_u_median"] = q([r["r_at_u_rel"] for r in sw], .5)
            rec["control_median"] = q([r["r_best_rel"] for r in ct], .5)
            rec["control_max"] = max(r["r_best_rel"] for r in ct)
            rec["verified64_median"] = q([r["r_verified64_rel"] for r in sw], .5)
            rec["verified32_median"] = q([r["r_verified32_rel"] for r in sw], .5)
            rec["rows"] = R[0]["rows"]
            rec["prompt_part_median"] = q([r["r_prompt_rel"] for r in sw], .5)
            rec["gen_part_median"] = q([r["r_gen_rel"] for r in sw], .5)
            rec["v_rms_median"] = q([r["v_rms"] for r in sw], .5)
            rec["stationary_frac"] = sum(r["stationarity"] < STATIONARY for r in sw) / len(sw)
            rec["neg_curvature_frac"] = sum(r["hess_min_rel"] < NEG_CURV for r in sw) / len(sw)
            nonzero = [r for r in sw if r["r_best_rel"] >= COLLISION]
            rec["local_min_frac_of_nonzero"] = (sum(r["stationarity"] < STATIONARY and r["hess_min_rel"] >= NEG_CURV
                                                    for r in nonzero) / len(nonzero)) if nonzero else None
            rec["stop_reasons"] = {k: sum(r["stop"] == k for r in sw) for k in sorted({r["stop"] for r in sw})}
            rec["seconds_median"] = st.median({r["prompt"]: r["seconds_layer"] for r in R}.values())
            per_layer.append(rec)
        agg[model] = per_layer
    summary = {"thresholds": {"collision": COLLISION, "neg_curvature": NEG_CURV, "stationary": STATIONARY},
               "models": agg, "missing": missing, "meta": meta}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"{len(rows)} rows -> {args.out / 'rows.csv'};  summary -> {args.out / 'summary.json'}")
    if missing:
        print(f"MISSING {len(missing)} results, e.g. {missing[:5]}")


if __name__ == "__main__":
    main()

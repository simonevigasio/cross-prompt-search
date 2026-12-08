"""Compare two runs of the many-prompt experiment swap by swap, e.g. the cluster run
(old search) against a small CPU run with the whitened code (scripts/run_many_cpu.sh).

    .venv/bin/python scripts/compare_many.py results/many results/many-cpu bn767-random

For each (prompt, layer) of the NEW run that the OLD run also has, swaps are matched by
(position, old token, new token). Values are r_best / RMS(H_p^l); per start: [v=u, random...].
The control's value is its best random start (its minimum is 0).
"""

import argparse
from pathlib import Path

import torch


def load(path):
    d = torch.load(path, map_location="cpu", weights_only=False)
    r, rms = d["result"], d["result"]["target_rms"]
    out = {}
    for i, lab in enumerate(d["labels"]):
        key = "control" if lab["kind"] == "control" else (lab["pos"], lab["old"], lab["new"])
        out[key] = dict(kind=lab["kind"], tok=f"{lab['old_tok']}->{lab['new_tok']}", best=r["r_best"][i].item() / rms,
                        starts=(r["r_final"][i] / rms).tolist(), stat=r["checks"]["stationarity"][i].item(),
                        stop=r["reason"][i][int(r["selected"][i])])
    return out, d["meta"]["search"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("old", type=Path)
    ap.add_argument("new", type=Path)
    ap.add_argument("model")
    args = ap.parse_args()
    files = sorted((args.new / args.model).glob("p*/layer_*.pt"),
                   key=lambda f: (int(f.stem.split("_")[1]), f.parent.name))
    if not files:
        raise SystemExit(f"no results under {args.new / args.model}")
    print(f"{'prompt':6} {'layer':>5} {'swap':24} {'old best':>9} {'new best':>9} {'new/old':>7}  "
          f"{'new per start':24} {'new stat.':>9} new stop")
    for f in files:
        layer = int(f.stem.split("_")[1])
        of = args.old / args.model / f.parent.name / f.name
        new, cfg = load(f)
        old = load(of)[0] if of.exists() else {}
        for key, n in sorted(new.items(), key=lambda kv: kv[0] == "control"):
            o = old.get(key)
            if key == "control":
                ob = min(o["starts"][1:]) if o else None
                nb = min(n["starts"][1:])
                name = "control q = p"
            else:
                ob, nb, name = (o["best"] if o else None), n["best"], f"{n['kind']:6} {n['tok']}"
            ratio = f"{nb / ob:7.2f}" if ob else "      –"
            print(f"{f.parent.name:6} {layer:>5} {name[:24]:24} {(f'{ob:.2e}' if ob else '–'):>9} {nb:9.2e} {ratio}  "
                  f"{' '.join(f'{x:.1e}' for x in n['starts']):24} {n['stat']:9.1e} {n['stop']}")
    print(f"\nnew run: whiten={cfg.get('whiten', False)} warmup_from_u={cfg.get('warmup_from_u', True)}; "
          "'–' = not in the old run (yet)")


if __name__ == "__main__":
    main()

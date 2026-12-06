"""Cross-prompt noise search over all layers of both random-weight ELF-B variants.

For each variant and layer l, observe H_p^l(theta, u) for the base prompt p and a fixed
noise u, then for each of the 10 one-token-swap prompts q (plus the control q = p) search

    min_v ||H_p^l(theta, u) - H_q^l(theta, v)||_F / sqrt(D)

from several starts (start 0: v = u; others: seeded N(0, I)).

Results: <out>/<variant>/layer_XX.pt, one file per (variant, layer), written when that
layer is done. Finished files are skipped, so an interrupted run resumes. Unless
--no-collect is given, <out>/summary.json is then rebuilt from all layer files
(scripts/collect.py does only that, e.g. after a Slurm array).

    .venv/bin/python scripts/run.py --out results/main                     # everything
    .venv/bin/python scripts/run.py --out results/main --variants direct --layers 12 --device cuda
"""

import argparse
import dataclasses
import json
from pathlib import Path
import sys
import time

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cps.elf import VARIANTS, load_observer   # noqa: E402
from cps.prompts import BASE_PROMPT, make_prompts   # noqa: E402
from cps.search import SearchConfig, double_observer, search   # noqa: E402
from scripts.collect import collect   # noqa: E402


def summarize(res, labels):
    """One JSON-friendly record per layer. Relative values are r / target_rms."""
    random_cols = slice(1, None)
    out = {"layer": res.layer, "D": res.D, "target_rms": res.target_rms, "seconds": res.seconds, "prompts": []}
    for i, label in enumerate(labels):
        control = label.startswith("control")
        # for the control the u-start is the trivial solution, so report random starts only
        b = res.best_residual[i, random_cols] if control else res.best_residual[i]
        out["prompts"].append({
            "label": label, "control": control,
            "r_at_u": res.init_residual[i, 0].item(),                       # v = u, no search
            "r_at_random_mean": res.init_residual[i, random_cols].mean().item(),
            "r_best": b.min().item(),
            "r_best_per_start": res.best_residual[i].tolist(),
            "r_final_per_start": res.final_residual[i].tolist(),
            "r_verified": res.verified[i].item(),       # from best v rounded to float32, float32 model
            "r_verified64": res.verified64[i].item(),   # from best v, float64 model
            "best_start": int(res.best_residual[i].argmin()),
            "best_v_rms": res.best_v_rms[i].item(),
            "best_v_dist_u": res.best_v_dist_u[i].item(),
        })
    return out


def pick_device(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name.startswith("cuda"):
        if not torch.cuda.is_available():
            raise SystemExit("--device cuda requested but CUDA is not available")
        # Residuals go down to ~1e-7 of RMS(H): TF32 matmuls (~1e-3 relative) would hide them.
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    return torch.device(name)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    ap.add_argument("--layers", nargs="+", type=int, default=list(range(13)), help="0 = block-1 input (control)")
    ap.add_argument("--max-length", type=int, default=32, help="n = P + J")
    ap.add_argument("--model-seed", type=int, default=0)
    ap.add_argument("--noise-seed", type=int, default=7, help="seed of the observed noise u")
    ap.add_argument("--n-prompts", type=int, default=10, help="use the first N swaps")
    ap.add_argument("--no-control", action="store_true", help="skip the q = p control")
    ap.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:1, ...")
    ap.add_argument("--no-collect", action="store_true", help="don't rebuild summary.json (parallel jobs)")
    for f in dataclasses.fields(SearchConfig):
        ap.add_argument("--" + f.name.replace("_", "-"), type=type(f.default), default=f.default)
    args = ap.parse_args()
    cfg = SearchConfig(**{f.name: getattr(args, f.name) for f in dataclasses.fields(SearchConfig)})
    device = pick_device(args.device)

    meta = {"args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
            "search": dataclasses.asdict(cfg), "base_prompt": BASE_PROMPT, "device": str(device),
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "torch": torch.__version__, "threads": torch.get_num_threads()}
    print(json.dumps(meta, indent=2), flush=True)
    args.out.mkdir(parents=True, exist_ok=True)

    for variant in args.variants:
        vdir = args.out / variant
        todo = [l for l in args.layers if not (vdir / f"layer_{l:02d}.pt").exists()]
        if not todo:
            print(f"== {variant}: all requested layers done", flush=True)
            continue
        obs = load_observer(variant, args.max_length, seed=args.model_seed, device=device)
        obs64 = double_observer(obs)
        p, qs, desc = make_prompts(obs.tokenizer)
        qs, labels = qs[:args.n_prompts], list(desc[:args.n_prompts])
        if not args.no_control:
            qs, labels = qs + [p], labels + ["control: q = p"]
        C_p = obs.encode(p)
        C_qs = torch.stack([obs.encode(q) for q in qs])
        J = args.max_length - len(p)
        u = torch.randn(J, obs.d_e, generator=torch.Generator().manual_seed(args.noise_seed)).to(device)
        print(f"== {variant}: d_e={obs.d_e}, P={len(p)}, J={J}, D={J * obs.elf.hidden_size}, "
              f"{len(qs)} prompts x {cfg.n_random_starts + 1} starts, layers {todo}", flush=True)

        vdir.mkdir(exist_ok=True)
        for layer in todo:
            res = search(obs, C_p, u, C_qs, layer, cfg, obs64=obs64)
            rec = summarize(res, labels)
            path = vdir / f"layer_{layer:02d}.pt"
            tmp = path.with_suffix(".tmp")
            torch.save({"summary": rec, "result": dataclasses.asdict(res), "meta": meta, "variant": variant,
                        "P": len(p), "J": J, "d_e": obs.d_e, "p": p, "qs": qs, "u": u.cpu(),
                        "labels": labels}, tmp)
            tmp.replace(path)   # atomic: a killed job never leaves a half-written result
            sw = [x["r_best"] / rec["target_rms"] for x in rec["prompts"] if not x["control"]]
            ctl = [x["r_best"] / rec["target_rms"] for x in rec["prompts"] if x["control"]]
            print(f"  l={layer:2d} done in {res.seconds:.0f}s  r_best/rms swaps: min {min(sw):.3e} "
                  f"max {max(sw):.3e}" + (f"  control {ctl[0]:.3e}" if ctl else ""), flush=True)
        del obs, obs64
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if not args.no_collect:
        collect(args.out)


if __name__ == "__main__":
    t = time.time()
    main()
    print(f"total {time.time() - t:.0f}s")

"""Cross-prompt noise search on any model of cps/models.py (ELF variants, Cola DLM, PixArt-α,
Plaid), with the whitened Levenberg-Marquardt search and local-minimum check of cps/many.py.
Same output format as scripts/run_many.py, so collect_many.py / report_many.py / peek_many.py
read the results.

For model M, prompt p with noise u, each one-token swap q (plus the control q = p) and each
layer l:   min_v ||H_p^l(u) - H_q^l(v)|| / sqrt(D),   from 1 + n_random_starts starts.

    python scripts/run_models.py --out results/models --model pixart-alpha --prompts 0 --layers 1 2 --device cuda

Defaults: 5 prompts x 10 swaps (5 positions x (1 nearest neighbour + 1 random)), all layers.
Output: <out>/<model>/p<NN>/layer_<LL>.pt, written atomically and skipped on re-runs.
"""

import argparse
import dataclasses
import json
from pathlib import Path
import sys
import time

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cps import models   # noqa: E402
from cps.data import apply_swap   # noqa: E402
from cps.lm import LMConfig   # noqa: E402
from cps.many import ManyConfig, search_layer   # noqa: E402
from scripts.run import pick_device   # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", required=True, choices=sorted(models.BACKENDS))
    ap.add_argument("--n-prompts", type=int, default=5, help="size of the prompt set")
    ap.add_argument("--prompts", nargs="+", type=int, default=None, help="indices into the set (default: all)")
    ap.add_argument("--layers", nargs="+", default=["all"], help="layer indices, or 'all' (1..depth)")
    ap.add_argument("--n-swaps", type=int, default=10)
    ap.add_argument("--n-positions", type=int, default=5)
    ap.add_argument("--swaps", nargs="+", type=int, default=None, help="keep only these swap indices")
    ap.add_argument("--swap-seed", type=int, default=0)
    ap.add_argument("--noise-seed", type=int, default=7, help="u of prompt i is drawn with seed noise_seed*1000 + i")
    ap.add_argument("--device", default="auto")
    for f in [*(f for f in dataclasses.fields(ManyConfig) if f.name != "lm"), *dataclasses.fields(LMConfig)]:
        if f.name in ("chunk", "check_chunk"):          # default: the model's (cps/models.py)
            ap.add_argument("--" + f.name.replace("_", "-"), type=int, default=None)
        elif isinstance(f.default, bool):
            ap.add_argument("--" + f.name.replace("_", "-"), action=argparse.BooleanOptionalAction, default=f.default)
        else:
            ap.add_argument("--" + f.name.replace("_", "-"), type=type(f.default), default=f.default)
    args = ap.parse_args()
    backend = models.get(args.model)
    args.chunk = backend.chunk if args.chunk is None else args.chunk
    args.check_chunk = backend.check_chunk if args.check_chunk is None else args.check_chunk
    lm = LMConfig(**{f.name: getattr(args, f.name) for f in dataclasses.fields(LMConfig)})
    cfg = ManyConfig(**{f.name: getattr(args, f.name) for f in dataclasses.fields(ManyConfig) if f.name != "lm"},
                     lm=lm)
    device = pick_device(args.device)
    layers = list(range(1, backend.depth + 1)) if args.layers == ["all"] else [int(x) for x in args.layers]
    prompt_ids = args.prompts if args.prompts is not None else list(range(args.n_prompts))
    out = args.out / args.model

    todo = [(pi, l) for pi in prompt_ids for l in layers if not (out / f"p{pi:02d}" / f"layer_{l:02d}.pt").exists()]
    if not todo:
        print(f"== {args.model}: done", flush=True)
        return
    obs, info = backend.load(max(layers), device)
    obs64 = obs.double()
    meta = {"args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
            "search": dataclasses.asdict(cfg), "model": info, "device": str(device),
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None, "torch": torch.__version__}
    print(json.dumps(meta, indent=2), flush=True)

    prompt_set = backend.prompts(obs, args.n_prompts)
    work = []                                   # encode everything first: PixArt then frees T5-XXL
    for pi in prompt_ids:
        pdir = out / f"p{pi:02d}"
        todo_l = [l for l in layers if not (pdir / f"layer_{l:02d}.pt").exists()]
        if not todo_l:
            print(f"== {args.model} p{pi:02d}: done", flush=True)
            continue
        text, ids = prompt_set[pi]
        swaps = backend.swaps(obs, ids, args.n_swaps, args.n_positions, args.swap_seed * 1000 + pi)
        if args.swaps is not None:
            swaps = [swaps[i] for i in args.swaps]
        qs = [apply_swap(ids, s) for s in swaps] + [ids]                 # last: control q = p
        C_p = obs.encode(ids)
        C_qs = torch.stack([obs.encode(q) for q in qs])
        labels = [dict(pos=s.pos, old=s.old, new=s.new, kind=s.kind, rank=s.rank,
                       old_tok=backend.token(obs, s.old), new_tok=backend.token(obs, s.new)) for s in swaps] + \
                 [dict(pos=-1, old=-1, new=-1, kind="control", rank=0, old_tok="", new_tok="")]
        work.append((pi, text, ids, todo_l, C_p, C_qs, labels))
    if hasattr(obs, "release_encoder"):
        obs.release_encoder()

    for pi, text, ids, todo_l, C_p, C_qs, labels in work:
        P, J = len(ids), obs.n_generated(len(ids))
        u = torch.randn(J, obs.d_e, generator=torch.Generator().manual_seed(args.noise_seed * 1000 + pi)).to(device)
        print(f"== {args.model} p{pi:02d} (P={P}, J={J}): {text!r}\n"
              f"   {len(labels) - 1} swaps + control, {cfg.n_random_starts + 1} starts, layers {todo_l}", flush=True)
        pdir = out / f"p{pi:02d}"
        pdir.mkdir(parents=True, exist_ok=True)
        for layer in todo_l:
            res = search_layer(obs, obs64, C_p, u, C_qs, layer, cfg, log=lambda s: print(s, flush=True))
            res.pop("best_v")
            path = pdir / f"layer_{layer:02d}.pt"
            tmp = path.with_suffix(".tmp")
            torch.save({"result": res, "labels": labels, "meta": meta, "model": args.model, "prompt": pi,
                        "prompt_row": pi, "prompt_text": text, "prompt_ids": ids, "P": P, "J": J,
                        "d_e": obs.d_e}, tmp)
            tmp.replace(path)
            rel = res["r_best"][:-1] / res["target_rms"]
            ch = res["checks"]
            print(f"  l={layer:2d} done in {res['seconds']:.0f}s  r/rms swaps median {rel.median():.3e} "
                  f"[{rel.min():.2e}, {rel.max():.2e}]  control {res['r_best'][-1] / res['target_rms']:.2e}  "
                  f"stationarity median {ch['stationarity'].median():.1e}  "
                  f"neg. curvature {int((ch['hess_min_rel'] < -1e-6).sum())}/{len(rel) + 1}", flush=True)
            if device.type == "cuda":
                torch.cuda.empty_cache()


if __name__ == "__main__":
    t = time.time()
    main()
    print(f"total {time.time() - t:.0f}s")

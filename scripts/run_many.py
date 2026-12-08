"""Many-prompt cross-prompt noise search (models x prompts x 100 swaps x layers).

For model M, prompt p (WMT14 De-En validation sentence) with noise u, and each of its
one-token swaps q (plus the control q = p), at each layer l:

    min_v ||H_p^l(theta, u) - H_q^l(theta, v)||_F / sqrt(D)

with Levenberg-Marquardt from 1 + n_random_starts starts, early stopping, and a
local-minimum check at the best point (cps/many.py, cps/lm.py).

Output: <out>/<model>/p<NN>/layer_<LL>.pt, one per (model, prompt, layer), written
atomically when done and skipped on re-runs. scripts/collect_many.py merges them.

    .venv/bin/python scripts/run_many.py --out results/many --model deen --prompts 0 1 --device cuda
"""

import argparse
import dataclasses
import json
from pathlib import Path
import sys
import time

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cps.data import apply_swap, make_swaps, select_prompts   # noqa: E402
from cps.elf import MODELS, load_model, load_t5   # noqa: E402
from cps.lm import LMConfig   # noqa: E402
from cps.many import ManyConfig, search_layer   # noqa: E402
from cps.search import double_observer   # noqa: E402
from scripts.run import pick_device   # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--prompts", nargs="+", type=int, default=list(range(20)), help="indices into the selection")
    ap.add_argument("--layers", nargs="+", type=int, default=list(range(13)), help="0 = block-1 input (control)")
    ap.add_argument("--n-prompts", type=int, default=20, help="size of the prompt selection")
    ap.add_argument("--min-len", type=int, default=6)
    ap.add_argument("--max-len", type=int, default=64)
    ap.add_argument("--prompt-seed", type=int, default=0)
    ap.add_argument("--n-swaps", type=int, default=100)
    ap.add_argument("--n-positions", type=int, default=10)
    ap.add_argument("--swaps", nargs="+", type=int, default=None,
                    help="keep only these indices of the n_swaps swaps (same swaps as a full run; small CPU runs)")
    ap.add_argument("--swap-seed", type=int, default=0)
    ap.add_argument("--noise-seed", type=int, default=7, help="u of prompt i is drawn with seed noise_seed*1000 + i")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--save-noise", action="store_true", help="also store the best noise v per swap (~25 MB/layer)")
    for f in [*(f for f in dataclasses.fields(ManyConfig) if f.name != "lm"), *dataclasses.fields(LMConfig)]:
        if isinstance(f.default, bool):     # --whiten / --no-whiten (type=bool would parse "False" as True)
            ap.add_argument("--" + f.name.replace("_", "-"), action=argparse.BooleanOptionalAction, default=f.default)
        else:
            ap.add_argument("--" + f.name.replace("_", "-"), type=type(f.default), default=f.default)
    args = ap.parse_args()
    lm = LMConfig(**{f.name: getattr(args, f.name) for f in dataclasses.fields(LMConfig)})
    cfg = ManyConfig(**{f.name: getattr(args, f.name) for f in dataclasses.fields(ManyConfig) if f.name != "lm"},
                     lm=lm)
    device = pick_device(args.device)

    obs, info = load_model(args.model, device=device)
    obs64 = double_observer(obs)
    meta = {"args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
            "search": dataclasses.asdict(cfg), "model": info, "device": str(device),
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None, "torch": torch.__version__}
    print(json.dumps(meta, indent=2), flush=True)

    # Same prompts and swaps for every model: swaps use T5-small's embedding table.
    prompts = select_prompts(args.n_prompts, args.min_len, args.max_len, seed=args.prompt_seed)
    _, t5_small = load_t5("google-t5/t5-small")
    emb = t5_small.get_input_embeddings().weight.detach().cpu()
    del t5_small
    tok = obs.tokenizer

    for pi in args.prompts:
        pr = prompts[pi]
        pdir = args.out / args.model / f"p{pi:02d}"
        todo = [l for l in args.layers if not (pdir / f"layer_{l:02d}.pt").exists()]
        if not todo:
            print(f"== {args.model} p{pi:02d}: done", flush=True)
            continue
        swaps = make_swaps(pr.ids, emb, args.n_swaps, args.n_positions, seed=args.swap_seed * 1000 + pi)
        if args.swaps is not None:
            swaps = [swaps[i] for i in args.swaps]
        qs = [apply_swap(pr.ids, s) for s in swaps] + [pr.ids]          # last: control q = p
        P = len(pr.ids)
        J = obs.max_length - P
        C_p = obs.encode(pr.ids)
        C_qs = torch.stack([obs.encode(q) for q in qs])
        u = torch.randn(J, obs.d_e, generator=torch.Generator().manual_seed(args.noise_seed * 1000 + pi)).to(device)
        labels = [dict(pos=s.pos, old=s.old, new=s.new, kind=s.kind, rank=s.rank,
                       old_tok=tok.convert_ids_to_tokens(s.old), new_tok=tok.convert_ids_to_tokens(s.new))
                  for s in swaps] + [dict(pos=-1, old=-1, new=-1, kind="control", rank=0, old_tok="", new_tok="")]
        print(f"== {args.model} p{pi:02d} (row {pr.index}, P={P}, J={J}): {pr.text!r}\n"
              f"   {len(swaps)} swaps + control, {cfg.n_random_starts + 1} starts, layers {todo}", flush=True)
        pdir.mkdir(parents=True, exist_ok=True)
        for layer in todo:
            res = search_layer(obs, obs64, C_p, u, C_qs, layer, cfg, log=lambda s: print(s, flush=True))
            if not args.save_noise:
                res.pop("best_v")
            path = pdir / f"layer_{layer:02d}.pt"
            tmp = path.with_suffix(".tmp")
            torch.save({"result": res, "labels": labels, "meta": meta, "model": args.model, "prompt": pi,
                        "prompt_row": pr.index, "prompt_text": pr.text, "prompt_ids": pr.ids, "P": P, "J": J,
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

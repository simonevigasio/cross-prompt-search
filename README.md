# Cross-prompt noise search in random-weight ELF-B

Can a prompt q that differs from p in a single token reproduce p's hidden states, if we
are free to choose q's noise? For each layer l we observe H_p^l(θ, u) for a fixed noise u,
and for each q we search

    min_v ‖H_p^l(θ, u) − H_q^l(θ, v)‖_F / √D,      D = J · 768

from several starts. This is done for every layer of two random-weight ELF-B models:

| name | text encoder (frozen, pretrained) | text projection |
|---|---|---|
| `bottleneck` | T5-small, d_e = 512 | ELF default: 512 → 128 → 768 |
| `direct` | T5-base, d_e = 768 | no bottleneck: one Linear 768 → 768 |

Both models use ELF-B's architecture (12 blocks, width 768, 4 + 4 + 4 prefix tokens). The
ELF weights come from ELF's own initializers (seed 0), which is the model at training step 0.

## Definitions

- **Hidden state.** H^l is the generated rows (J × 768) of block l's output at the first
  step of ELF's conditional ODE sampler, at t = 0. The model input is z = [C(p); 2·u] with
  self-conditioning [C(p); 0], self-cond-CFG scale 1, and the mode tokens switched off.
  C(p) = T5(p) / 0.2. Layer 0 is the input of block 1; it doesn't depend on the prompt, so
  it serves as a control. `tests/test_elf.py` checks that the wrapper equals the official
  `ELF.forward` bit for bit at every layer.
- **Prompts.** p = "The quick brown fox jumps over the lazy dog." (13 T5 tokens with
  `</s>`). There are 10 prompts q, each with exactly one token replaced, so P is the same
  (`cps/prompts.py`). There is also a **control q = p**, where the minimum is known to be 0:
  it measures how close the optimizer gets to a global minimum.
- **Search** (`cps/search.py`). Each q gets one start at v = u plus `--n-random-starts`
  seeded N(0, I) starts. All (q, start) pairs run as one batch of independent problems.
  The optimizer is Adam (cosine schedule) followed by L-BFGS with a strong-Wolfe line search.
- **Parametrization.** H^l depends on v only through the linear code k = σ·v·G
  (G = W^Z·L with the bottleneck, W^Z·W_1 without). The search optimizes k, which gives the
  same minimum value. The reason is conditioning: for `direct`, cond(G) ≈ 10^6, which makes
  descent in v stall. The noise is recovered as the minimum-norm v with σ·v·G = k (the most
  likely Gaussian noise for that code, with G formed and inverted in float64), and the
  residual is recomputed from that v:
  - `r_verified64`: float64 model. This should equal the search's value.
  - `r_verified`: v rounded to float32, float32 model. For `direct`, v can be very large
    and float32 cancellation then limits the match to about 1e-4.
- **Outputs per (model, layer).** These are the best r per q and per start, r at v = u
  (no search), the RMS of H_p (to make values relative), the size of the best v
  (≈ 1 for a typical Gaussian draw), its distance to u, and the convergence curves.

## Running on AAU AI-LAB / AI Cloud (Slurm + Singularity)

Copy the repository to the cluster, without the local venv, caches or results:

```bash
rsync -av --exclude .venv --exclude .venv-aau --exclude .deps --exclude .cache \
  --exclude results --exclude logs --exclude __pycache__ \
  ./ <user>@<front-end>:~/cross-prompt-search/
```

Then, on the front-end node, from the repository root:

```bash
# 1. once, needs internet: venv on the PyTorch container, packages, ELF code, T5 weights, tests
srun --mem=16G --cpus-per-task=4 --gres=gpu:1 --time=01:00:00 bash slurm/setup.sh
#    (no internet on compute nodes? run `bash slurm/setup.sh` directly on the front-end)

# 2. the experiment: one GPU job per (model, layer) = 26 tasks, then the report
jid=$(sbatch --parsable --array=0-25 slurm/run.sbatch)
sbatch --dependency=afterany:$jid slurm/report.sh

# progress / results
squeue --me
tail -f logs/cps_<jobid>_<task>.out
#    results/main/summary.json, results/main/residual_by_layer.png, results/main/table.md
```

The tasks are numbered as follows: 0–12 are `bottleneck` layers 0–12, and 13–25 are
`direct` layers 0–12. The defaults (`slurm/run.sbatch`) are 1 + 15 starts, 500 Adam steps
(lr 0.1) and 500 L-BFGS iterations. Override them with environment variables, for example:

```bash
STARTS=31 LBFGS=1000 OUT=results/long sbatch --array=0-25 slurm/run.sbatch
VARIANTS=direct sbatch --array=0-12 slurm/run.sbatch            # one model only
SPLIT=model sbatch --array=0-1 slurm/run.sbatch                  # one job per model, layers in sequence
```

Each finished (model, layer) is saved atomically and skipped on resubmission, so rerunning
the same command only computes what is missing. `slurm/report.sh` (or `scripts/collect.py`)
lists missing layers.

## Running locally

```bash
python -m venv .venv && .venv/bin/pip install -e . pytest
.venv/bin/python scripts/prepare_elf.py && .venv/bin/python scripts/prefetch.py
.venv/bin/python -m pytest -q
.venv/bin/python scripts/run.py --out results/main --device auto \
    --n-random-starts 15 --steps 500 --lr 0.1 --lbfgs-iters 500
.venv/bin/python scripts/report.py results/main
```

On a CPU the full grid takes many hours (about 10 s per full-depth step on a 15 W laptop).

## Layout

```
cps/elf.py          random-weight ELF-B variants, H^l(θ, u), the code parametrization
cps/prompts.py      p and the 10 one-token swaps
cps/search.py       the multi-start search (Adam + L-BFGS), recovery of v, float64 recheck
scripts/run.py      experiment driver (one result file per model and layer)
scripts/collect.py  per-layer files -> summary.json
scripts/report.py   summary.json -> figure + markdown table
slurm/              AAU cluster: setup, array job, report job
tests/              wrapper == official forward, code parametrization, search sanity checks
```

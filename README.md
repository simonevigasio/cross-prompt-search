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

---

# Experiment 2: many prompts, four models, Levenberg–Marquardt

The same question, at scale. It covers 20 prompts × 100 one-token swaps × 13 layers × 4 models.

| model | weights | encoder | text projection |
|---|---|---|---|
| `deen` | **trained** ELF-B De-En checkpoint (EMA weights, step 880,600) | T5-small | bottleneck 128 |
| `elfb-random` | random, seed 0 (the same network as `deen`, untrained) | T5-small | bottleneck 128 |
| `bn767-random` | random, seed 0 | T5-base | bottleneck 767 (768 → 767 → 768) |
| `direct-random` | random, seed 0 | T5-base | none (768 → 768) |

`bn767-random` and `direct-random` differ by one dimension per generated row: 767
adjustable code entries against 768 values to match, versus 768 against 768.

All four models use n = 128 (the De-En `max_length`), the first conditional sampler step
at t = 0, and the observation H^l = generated rows of block l.

- **Prompts** (`cps/data.py`): 20 German source sentences from the WMT14 De-En validation
  set, exactly as the De-En model receives them (T5 ids ending in `</s>`). Their lengths P
  are spread evenly from 6 to 64, so J = 128 − P ranges from 122 down to 64.
- **Swaps:** 100 per prompt, spread over up to 10 positions (never `</s>`). At each
  position, half are the **nearest neighbours** of the original token in T5-small's
  embedding (the hardest cases) and half are **random** tokens. Only ordinary tokens are
  used: no special or sentinel tokens. Every model gets the same token ids.
- **Search** (`cps/lm.py`, `cps/many.py`): per swap, 1 + 3 starts (v = u plus three
  random starts). Each start gets a short Adam warm-up and then Levenberg–Marquardt
  (matrix-free: conjugate gradient with forward- and reverse-mode Jacobian products).
  Each problem stops early when it reaches the float32 floor, stops improving, or stalls.
  The control q = p is included, as before.
- **Local-minimum check** at the best start of each swap:
  - *stationarity* s = ‖Jᵀr‖ / (σ_max(J)·‖r‖), which is 0 at a stationary point
  - a 20-step Lanczos estimate of the full Hessian's smallest eigenvalue. A clearly
    negative value proves the point is not a local minimum. A non-negative value means
    no negative curvature was found, which supports a local minimum but doesn't prove it.

## On AAU AI-LAB / AI Cloud

```bash
srun --mem=16G --cpus-per-task=4 --gres=gpu:1 --time=01:00:00 bash slurm/setup.sh   # again: new downloads

# pilot first: one prompt of the trained model, to measure the time per job
jid=$(MODELS=deen sbatch --parsable --array=0 slurm/run_many.sbatch)

# everything: 4 models x 20 prompts = 80 jobs (each: all 13 layers of one prompt)
jid=$(sbatch --parsable --array=0-79 slurm/run_many.sbatch)
sbatch --dependency=afterany:$jid slurm/report_many.sh
```

Results go to `results/many/`:
- `rows.csv`: one row per model × prompt × layer × swap
- `summary.json`: per-layer aggregates, plus the list of missing results
- `table.md`
- `residual_by_layer.png`, `collisions_and_local_minima.png`, `nn_vs_random_swaps.png`

Resubmitting computes only the missing (model, prompt, layer) results. If the GPU runs out
of memory, lower `CHUNK` and `CHECK_CHUNK`.

## Search v2: whitened code (rerun of `bn767-random` and `direct-random`)

The first run of `bn767-random` did not converge: its control q = p stayed at r/RMS ≈ 4e-4 to
5e-3, the same level as the swaps, even at layer 0 where the problem is linear. Every problem stopped at
`max_iters`. The cause is the code-to-row map `proj2`: a random 767 × 768 matrix with cond ≈ 1e3
(128 × 768 for `elfb-random`: cond ≈ 2), so JᵀJ has cond ≈ 1e6, and Levenberg–Marquardt with
λI damping and truncated CG barely moves along the weak directions. Also, the Adam
warm-up moved the start v = u off its exact solution.

Since v2 (now the default), LM searches over the whitened code w, with k = w·M
(`Observer.code_whitener`), and only the random starts get the Adam warm-up. `--no-whiten
--warmup-from-u` restores the first run's search. On p00 with the whitened code, the control
reaches the float32 floor from random starts at layers 0 and 1, and the swaps at layer 1
converge to the same r/RMS ≈ 2.5e-4 from all 4 starts.

Run it in its own output folder (finished layers are skipped, so `results/many` would be
left as it is). **Do not sync new code into a folder whose array tasks are still pending:**
a task loads the code when it starts.

```bash
OUT=results/many-v2 MODELS=bn767-random sbatch --array=0-19 slurm/run_many.sbatch
OUT=results/many-v2 MODELS=direct-random sbatch --array=0-19 slurm/run_many.sbatch
OUT=results/many-v2 bash slurm/report_many.sh        # or: python scripts/peek_many.py results/many-v2 bn767-random
```

# Experiment 3: more models (ELF bn767 and direct, Cola DLM; LangFlow, PixArt-α and Plaid prepared)

The same search (whitened Levenberg–Marquardt, `cps/many.py`) on models whose noise enters
each generated row through a k-dimensional map with k < d. All four run behind one interface
(`cps/models.py`) and one driver (`scripts/run_models.py`). `direct-random` and `langflow`
(k = d) are positive controls, one with random weights and one trained. By Proposition 1.3 of the
injectivity note, every observation of p is also an observation of q, so their swaps should
collide wherever the search converges. LangFlow, PixArt-α and Plaid are prepared but not in the
default run. PixArt-α and Plaid need much more memory and much larger downloads. LangFlow does
not converge yet: on CPU, at layer 1, the control q = p stops at r/RMS ≈ 1e-3 after 80 LM
iterations, although it reaches the float32 floor at layer 0. Each observer reproduces the
model's own first sampler step, and a test checks it against the upstream code.

| model | weights | noise k / width d | how the prompt enters | test |
|---|---|---|---|---|
| `bn767-random` | ELF-B random, T5-base, bottleneck 767 | 767 / 768 | in context | `tests/test_elf.py` |
| `direct-random` | ELF-B random, T5-base, no bottleneck | 768 / 768 (k = d: collisions expected) | in context | `tests/test_elf.py` |
| `cola-dlm` | [Cola DLM](https://huggingface.co/ByteDance-Seed/Cola-DLM), trained | 16 / 2048 | in context (block-causal, cached prefix); **QK-LayerNorm** | `tests/test_cola.py` |
| `pixart-alpha` (optional) | [PixArt-XL-2-512x512](https://huggingface.co/PixArt-alpha/PixArt-XL-2-512x512), trained | 16 / 1152 | **cross-attention** only (T5-XXL states) | `tests/test_pixart.py` |
| `langflow` (optional) | [LangFlow LM1B](https://huggingface.co/Continuous-Rivals-Discrete/langflow-lm1b), trained | 768 / 768 (k = d: collisions expected) | in context, **unconditional model** (below) | `tests/test_langflow.py` |
| `plaid` (optional) | [Plaid 1B](https://github.com/igul222/plaid), trained | 16 / 2048 | in context, **not upstream's sampler** (below) | `tests/test_plaid.py` |

Observations, all at the first sampler step, with the conditional branch where there is CFG:

- **Cola DLM** (`cps/cola.py`): the prompt's VAE latents (P × 16, with P a multiple of the
  block size 16) pass through the DiT at t = 0, and their keys and values are cached. The first
  generated block is noise (16 × 16) at t = 1000. H^l holds that block's rows after DiT block l.
- **PixArt-α** (`cps/pixart.py`): the latent is noise of size 4 × 64 × 64, cut into 2 × 2
  patches, so J = 1024 rows of 16 numbers each. The timestep is t = 999 (DPM-Solver, 20 steps).
  The prompt enters as T5-XXL states (with `</s>`, no padding) through cross-attention.
  adaLN-single depends only on t. H^l holds the image tokens after block l. This is case (b)
  of the injectivity note: cross-attention, no QK-norm, no prompt-dependent adaLN.
- **Plaid** (`cps/plaid.py`, a pure-PyTorch rewrite whose parameter names match upstream):
  upstream conditions on a prompt only through a guidance gradient, so its first-step hidden
  states do not depend on the prompt. Here the prompt is put **in context** instead: prompt
  rows are α·E[p] (the forward-process mean) at γ₁, and generated rows are noise. The total
  sequence is 256 rows, attention is bidirectional, and the blocks run in float32, whereas
  upstream uses bf16.
- **LangFlow** (`cps/langflow.py`, calls the official modules through `trust_remote_code` at
  the pinned revision): the model is unconditional and its sampler takes no prompt. The prompt
  is put in context with the same rule as Plaid: prompt rows are α·E[p] at the first-step
  γ₁ ≈ 14.7, so α ≈ 6e-4, and generated rows are noise, over 128 positions. Each row enters as
  z·(I + W_a)ᵀ through `self_cond_proj`. This map has condition number about 8e4, which the
  whitened search handles.
- **bn767-random**, **direct-random**: as in experiment 2.

Default size: **5 prompts × 10 swaps** (5 positions × (1 nearest neighbour + 1 random)) + the
control q = p, 1 + 3 starts, every layer (ELF 12, Cola 24, LangFlow 12; PixArt 28, Plaid 24).

## Through GitHub, on AAU AI-LAB / AI Cloud

```bash
# locally: commit and push;  on the front-end node (has internet):
git clone https://github.com/simonevigasio/cross-prompt-search.git && cd cross-prompt-search
#   (or, in an existing clone:  git pull)
bash slurm/setup.sh          # venv, packages, pinned code in .deps/, ~10 GB of weights, tests
#   MODELS_PREFETCH="cola-dlm langflow pixart-alpha plaid" bash slurm/setup.sh   adds the optional models

jid=$(sbatch --parsable --array=0-14 slurm/run_models.sbatch)    # 3 models x 5 prompts
sbatch --dependency=afterany:$jid slurm/report_models.sh
squeue --me;  tail -f logs/models_<jobid>_<task>.out
```

Tasks 0–4 run `bn767-random`, 5–9 `direct-random` and 10–14 `cola-dlm`. The optional models run
on request, for example `MODELS="pixart-alpha plaid" sbatch --array=0-9 slurm/run_models.sbatch`. Each
task runs every layer of one prompt. To run one model only, use for example
`MODELS=pixart-alpha sbatch --array=0-4 slurm/run_models.sbatch`. To change the size, set
`N_PROMPTS`, `N_SWAPS`, `N_POSITIONS`, `LAYERS` or `STARTS`.

Results go to `results/models/`: `rows.csv`, `summary.json`, `table.md` and the figures.
`python scripts/peek_many.py results/models <model> --n-prompts 5 --layers 29` gives a quick
look at one model while the jobs run.

Pinned versions:
- Cola DLM code 7d1daee, weights c1eafdd;
- LangFlow d5d395d (tokenizer bert-base-uncased 86b5e09);
- PixArt-α snapshot 50f7021;
- Plaid code e7d5cf8, weights from release v1.0.0.

`scripts/prefetch_models.py` lists all of them.

## Cola DLM, CPU-sized (local)

```bash
python -m venv --system-site-packages .venv-cola
.venv-cola/bin/pip install "rotary-embedding-torch>=0.8.6" "diffusers==0.31.0" mup pytest
.venv-cola/bin/python scripts/prefetch_models.py --models cola-dlm
.venv-cola/bin/python -m pytest -q tests/test_cola.py tests/test_pixart.py tests/test_plaid.py
PY=.venv-cola/bin/python RUNNER=scripts/run_models.py MODEL=cola-dlm PROMPTS="0 1 2" \
  bash scripts/run_many_cpu.sh
.venv/bin/python scripts/peek_many.py results/many-cpu cola-dlm --n-prompts 3
```

# Experiment 4: prompt rows + generated rows (ELF De-En, ELF XSum, ELF random, ELF direct, Cola DLM)

The search of experiment 3, with a larger observation: H^l holds **every prompt row and every
generated row** after block l, (P + J) × d. ELF's 12 prefix tokens (time, self-cond CFG, mode) are
not part of it. The residual is ‖H_p^l(u) − H_q^l(v)‖_F / √D with D = (P + J)·d, relative to the RMS
of the same rows. For each q the residual of the recovered v is also split as
r² = r_prompt² + r_gen², with both parts divided by the same √D.

| model | weights | n | prompts |
|---|---|---|---|
| `deen` | ELF-B De-En, trained | 128 | WMT14 De-En validation, P from 6 to 64 |
| `xsum` | [ELF-B XSum](https://huggingface.co/embedded-language-flows/ELF-B-xsum-torch) @ aca4abd, EMA, step 39,800 | 1088 | XSum validation documents, P = 64, 304, 544, 784, 1024 |
| `elfb-random` | ELF-B random, T5-small, bottleneck 128 | 128 | as `deen` |
| `direct-random` | ELF-B random, T5-base, no bottleneck | 128 | as `deen` |
| `cola-dlm` | Cola DLM, trained | P + 16 | as in experiment 3 |

What changes with the prompt rows:

- **ELF.** Attention is bidirectional, so from layer 1 on the prompt rows depend on the noise
  too. At layer 0 they are text_proj(self_cond_proj([C(q); C(q)])), fixed by q, so for q ≠ p the
  residual is bounded away from 0 there. The noise still has J × k free numbers, but there are
  now P × 768 more values to match. So even `direct-random` (k = d) has no reason to collide.
- **Cola DLM.** The prefix runs block-causally at t = 0 and never sees the generated block. Its rows
  depend on the prompt only, not on the noise. The prompt part of the residual is therefore the
  constant ‖H_p^pre − H_q^pre‖, and the search over the generated rows is the same as in
  experiment 3.

`tests/test_elf.py` checks the ELF rows against the official forward. `tests/test_cola.py` checks
the Cola rows against one official pass over [prefix; block], with the block-causal mask and a
timestep per token.

```bash
git pull && bash slurm/setup.sh          # once: downloads the XSum checkpoint and validation set
jid=$(OUT=results/models-full ROWS=all MODELS="deen xsum elfb-random direct-random cola-dlm" \
      sbatch --parsable --array=0-24 slurm/run_models.sbatch)
OUT=results/models-full sbatch --dependency=afterany:$jid slurm/report_models.sh
```

The tasks are numbered as follows: 0–4 `deen`, 5–9 `xsum`, 10–14 `elfb-random`, 15–19
`direct-random` and 20–24 `cola-dlm`. With n = 1088, `xsum` is much slower and uses batches of 4
problems (2 for the local-minimum check). Its long prompts may need several requeues. If the
GPU runs out of memory, lower `CHUNK` and `CHECK_CHUNK`. `table.md` has two extra columns: the
prompt part and the generated part of the residual.

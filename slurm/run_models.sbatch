#!/bin/bash
# Multi-model cross-prompt noise search (scripts/run_models.py) on AAU AI-LAB / AI Cloud.
# From the repository root, after slurm/setup.sh:
#
#   jid=$(sbatch --parsable --array=0-14 slurm/run_models.sbatch)     # 3 models x 5 prompts
#   sbatch --dependency=afterany:$jid slurm/report_models.sh
#
# Task i -> model MODELS[i / N_PROMPTS], prompt i % N_PROMPTS; each task runs every layer of its
# prompt (10 swaps + the control q = p, 1 + STARTS starts, whitened Levenberg-Marquardt,
# local-minimum check). MODELS defaults to "bn767-random direct-random cola-dlm":
#   tasks  0-4  = bn767-random (ELF-B random, bottleneck 767)   5-9 = direct-random (no bottleneck)
#   tasks 10-14 = cola-dlm (Cola DLM)
# Optional models (fetch them first, see slurm/setup.sh):
#   MODELS="pixart-alpha plaid" sbatch --array=0-9 slurm/run_models.sbatch
#   MODELS=langflow sbatch --array=0-4 slurm/run_models.sbatch   (search not converging yet: README)
# One model only:  MODELS=pixart-alpha sbatch --array=0-4 slurm/run_models.sbatch
#
# Experiment 4: observe the prompt rows and the generated rows (ROWS=all), 5 models x 5 prompts:
#   OUT=results/models-full ROWS=all MODELS="deen xsum elfb-random direct-random cola-dlm" \
#     sbatch --array=0-24 slurm/run_models.sbatch
#   tasks 0-4 deen, 5-9 xsum (n = 1088: the slow ones), 10-14 elfb-random, 15-19 direct-random,
#   20-24 cola-dlm
#
# Overridable from the environment:
#   OUT=results/models  MODELS="..."  N_PROMPTS=5  N_SWAPS=10  N_POSITIONS=5  LAYERS=all
#   STARTS=3          random starts per q (plus the start v = u)
#   ROWS=generated    observed rows: "generated", or "all" (prompt + generated; ELF and Cola only)
#   CHUNK, CHECK_CHUNK  (q, start) problems per GPU batch and per local-minimum-check batch;
#                     default per model (cps/models.py: ELF/Cola 32/16, xsum 4/2, Plaid 8/4, PixArt 4/2).
#                     Lower them if the GPU runs out of memory.
#   EXTRA="..."       more scripts/run_models.py options
#
# Every (model, prompt, layer) is saved atomically when done and skipped on re-runs.
# Shortly before the time limit the job requeues itself (up to MAX_RESTARTS times).
# Logs: logs/models_<jobid>_<task>.out (appended across restarts).
#
#SBATCH --job-name=cps-models
#SBATCH --output=logs/models_%A_%a.out
#SBATCH --error=logs/models_%A_%a.err
#SBATCH --open-mode=append
#SBATCH --gres=gpu:1
# V100 nodes (compute capability 7.0) are too old for the container's PyTorch.
#SBATCH --exclude=nv-ai-02,nv-ai-03
#SBATCH --cpus-per-task=4
# PixArt-α (optional) loads the T5-XXL encoder (19 GB in float32) before moving it to the GPU.
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --signal=B:USR1@600

set -uo pipefail
source "${SLURM_SUBMIT_DIR:?submit with sbatch from the repository root}/slurm/common.sh"

OUT=${OUT:-results/models}
read -r -a ALL_MODELS <<< "${MODELS:-bn767-random direct-random cola-dlm}"
N_PROMPTS=${N_PROMPTS:-5} N_SWAPS=${N_SWAPS:-10} N_POSITIONS=${N_POSITIONS:-5}
LAYERS=${LAYERS:-all}
STARTS=${STARTS:-3}
ROWS=${ROWS:-generated}
CHUNK_ARGS=()
[ -n "${CHUNK:-}" ] && CHUNK_ARGS+=(--chunk "$CHUNK")
[ -n "${CHECK_CHUNK:-}" ] && CHUNK_ARGS+=(--check-chunk "$CHECK_CHUNK")
EXTRA=${EXTRA:-}
MAX_RESTARTS=${MAX_RESTARTS:-5}

i=${SLURM_ARRAY_TASK_ID:-0}
MODEL=${ALL_MODELS[$((i / N_PROMPTS))]:?array index $i out of range: use --array=0-$((${#ALL_MODELS[@]} * N_PROMPTS - 1))}
PROMPT=$((i % N_PROMPTS))

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1   # everything was downloaded by slurm/setup.sh

restarts=$(scontrol show job "$SLURM_JOB_ID" | grep -o 'Restarts=[0-9]*' | cut -d= -f2)
restarts=${restarts:-0}
echo "=== $(date) job $SLURM_JOB_ID task $i on $(hostname), restart $restarts/$MAX_RESTARTS"
echo "model=$MODEL prompt=$PROMPT/$N_PROMPTS layers=$LAYERS swaps=$N_SWAPS out=$OUT starts=1+$STARTS rows=$ROWS chunk=${CHUNK:-model default}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

limit_handler() {
  echo "=== $(date) time limit approaching"
  if [ "$restarts" -lt "$MAX_RESTARTS" ]; then
    echo "requeueing $SLURM_JOB_ID (finished layers are kept)"
    scontrol requeue "$SLURM_JOB_ID"
    exit 0
  fi
  echo "maximum restarts reached; resubmit the same command to continue"
  exit 1
}
trap limit_handler USR1
cancel_handler() {
  echo "=== $(date) cancelled (scancel or node failure): not requeueing; submit again to resume"
  exit 143
}
trap cancel_handler TERM

# shellcheck disable=SC2086
srun "${CONTAINER_CMD[@]}" bash -c 'source "$0/bin/activate" && exec python "$@"' "$VENV" \
  scripts/run_models.py --out "$OUT" --model "$MODEL" --n-prompts "$N_PROMPTS" --prompts "$PROMPT" \
  --layers $LAYERS --n-swaps "$N_SWAPS" --n-positions "$N_POSITIONS" --device cuda \
  --n-random-starts "$STARTS" --rows "$ROWS" ${CHUNK_ARGS[@]+"${CHUNK_ARGS[@]}"} $EXTRA &
wait $!
status=$?
echo "=== $(date) finished with status $status"
exit $status

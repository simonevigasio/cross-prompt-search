#!/bin/bash
# Many-prompt cross-prompt noise search on AAU AI-LAB / AI Cloud. From the repository root,
# after slurm/setup.sh:
#
#   jid=$(sbatch --parsable --array=0-79 slurm/run_many.sbatch)          # 4 models x 20 prompts
#   sbatch --dependency=afterany:$jid slurm/report_many.sh                # merge + figures
#
# Task i -> model MODELS[i / 20], prompt i % 20; each task runs all 13 layers of its prompt
# (100 swaps + the control q = p, 1 + STARTS starts, Levenberg-Marquardt, local-minimum check).
# MODELS defaults to "deen elfb-random bn767-random direct-random", so
#   tasks  0-19 = deen (trained De-En checkpoint)        20-39 = elfb-random (T5-small, bottleneck 128)
#   tasks 40-59 = bn767-random (T5-base, bottleneck 767) 60-79 = direct-random (T5-base, no bottleneck)
# One model only, e.g. the trained checkpoint:  MODELS=deen sbatch --array=0-19 slurm/run_many.sbatch
#
# Overridable from the environment:
#   OUT=results/many  MODELS="..."  N_PROMPTS=20  LAYERS="0 1 ... 12"
#   STARTS=3          random starts per q (plus the start v = u)
#   CHUNK=32          (q, start) problems per GPU batch; lower it if the GPU runs out of memory
#   CHECK_CHUNK=16    problems per local-minimum-check batch (double backward: more memory)
#   EXTRA="..."       more scripts/run_many.py options, e.g. EXTRA="--max-iters 120 --save-noise"
#
# Every (model, prompt, layer) is saved atomically when done and skipped on re-runs, so
# resubmitting the same command computes only what is missing. Shortly before the time limit
# the job requeues itself (up to MAX_RESTARTS times); the interrupted layer restarts.
# Logs: logs/many_<jobid>_<task>.out (appended across restarts).
#
#SBATCH --job-name=cps-many
#SBATCH --output=logs/many_%A_%a.out
#SBATCH --error=logs/many_%A_%a.err
#SBATCH --open-mode=append
#SBATCH --gres=gpu:1
# The V100 nodes (compute capability 7.0) are too old for the container's PyTorch
# (needs >= 7.5): jobs there fail with "no kernel image is available for execution".
#SBATCH --exclude=nv-ai-02,nv-ai-03
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
# The time-limit warning is USR1, not TERM: scancel sends TERM, and a cancelled job must not
# requeue itself.
#SBATCH --signal=B:USR1@600

set -uo pipefail
source "${SLURM_SUBMIT_DIR:?submit with sbatch from the repository root}/slurm/common.sh"

OUT=${OUT:-results/many}
read -r -a ALL_MODELS <<< "${MODELS:-deen elfb-random bn767-random direct-random}"
N_PROMPTS=${N_PROMPTS:-20}
LAYERS=${LAYERS:-"0 1 2 3 4 5 6 7 8 9 10 11 12"}
STARTS=${STARTS:-3} CHUNK=${CHUNK:-32} CHECK_CHUNK=${CHECK_CHUNK:-16}
EXTRA=${EXTRA:-}
MAX_RESTARTS=${MAX_RESTARTS:-5}

i=${SLURM_ARRAY_TASK_ID:-0}
MODEL=${ALL_MODELS[$((i / N_PROMPTS))]:?array index $i out of range: use --array=0-$((${#ALL_MODELS[@]} * N_PROMPTS - 1))}
PROMPT=$((i % N_PROMPTS))

# Everything was downloaded by slurm/setup.sh; never touch the network from compute nodes.
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

restarts=$(scontrol show job "$SLURM_JOB_ID" | grep -o 'Restarts=[0-9]*' | cut -d= -f2)
restarts=${restarts:-0}
echo "=== $(date) job $SLURM_JOB_ID task $i on $(hostname), restart $restarts/$MAX_RESTARTS"
echo "model=$MODEL prompt=$PROMPT layers=$LAYERS out=$OUT starts=1+$STARTS chunk=$CHUNK container=$CONTAINER"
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
  scripts/run_many.py --out "$OUT" --model "$MODEL" --prompts "$PROMPT" --layers $LAYERS \
  --n-prompts "$N_PROMPTS" --device cuda --n-random-starts "$STARTS" --chunk "$CHUNK" \
  --check-chunk "$CHECK_CHUNK" $EXTRA &
wait $!
status=$?
echo "=== $(date) finished with status $status"
exit $status

#!/bin/bash
# Cross-prompt noise search on AAU AI-LAB / AI Cloud. From the repository root, after
# slurm/setup.sh:
#
#   sbatch --array=0-25 slurm/run.sbatch          # one GPU job per (model, layer): 2 x 13 tasks
#   sbatch slurm/report.sh                        # afterwards: summary.json, figure, table
#
#   or both at once, the report waiting for the array:
#   jid=$(sbatch --parsable --array=0-25 slurm/run.sbatch) && sbatch --dependency=afterany:$jid slurm/report.sh
#
# Task i -> model VARIANTS[i / 13], layer i % 13 (0 = block-1 input, a control; 1..12 =
# blocks). VARIANTS defaults to "bottleneck direct", so tasks 0-12 = bottleneck, 13-25 = direct.
# SPLIT=model gives one task per model, all 13 layers in sequence: sbatch --array=0-1 ...
#
# Overridable from the environment (defaults are the full experiment):
#   OUT=results/main  VARIANTS="bottleneck direct"  SPLIT=layer|model
#   STARTS=15         random starts per prompt (plus the start v = u)
#   STEPS=500         Adam steps        LR=0.1
#   LBFGS=500         L-BFGS iterations after Adam
#   MAX_LENGTH=32     n = P + J (P = 13 prompt tokens, so J = 19 generated rows)
#   EXTRA="..."       more scripts/run.py options, e.g. EXTRA="--model-seed 1"
#
# A (model, layer) result is written atomically when that layer is done and skipped on
# re-runs, so resubmitting the same command only computes what is missing. Shortly before
# the time limit the job requeues itself (up to MAX_RESTARTS times); the interrupted layer
# then restarts from scratch. Logs: logs/cps_<jobid>_<task>.out (appended across restarts).
#
#SBATCH --job-name=cps
#SBATCH --output=logs/cps_%A_%a.out
#SBATCH --error=logs/cps_%A_%a.err
#SBATCH --open-mode=append
#SBATCH --gres=gpu:1
# The V100 nodes (compute capability 7.0) are too old for the container's PyTorch
# (needs >= 7.5): jobs there fail with "no kernel image is available for execution".
#SBATCH --exclude=nv-ai-02,nv-ai-03
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=12:00:00
# The time-limit warning is USR1, not TERM: scancel sends TERM, and a cancelled job must not
# requeue itself.
#SBATCH --signal=B:USR1@600

set -uo pipefail
source "${SLURM_SUBMIT_DIR:?submit with sbatch from the repository root}/slurm/common.sh"

OUT=${OUT:-results/main}
read -r -a ALL_VARIANTS <<< "${VARIANTS:-bottleneck direct}"
SPLIT=${SPLIT:-layer}
STARTS=${STARTS:-15} STEPS=${STEPS:-500} LR=${LR:-0.1} LBFGS=${LBFGS:-500} MAX_LENGTH=${MAX_LENGTH:-32}
EXTRA=${EXTRA:-}
MAX_RESTARTS=${MAX_RESTARTS:-3}
NL=13

i=${SLURM_ARRAY_TASK_ID:-0}
if [ "$SPLIT" = layer ]; then
  VARIANT=${ALL_VARIANTS[$((i / NL))]:?array index $i out of range: use --array=0-$((${#ALL_VARIANTS[@]} * NL - 1))}
  LAYERS=$((i % NL))
elif [ "$SPLIT" = model ]; then
  VARIANT=${ALL_VARIANTS[$i]:?array index $i out of range: use --array=0-$((${#ALL_VARIANTS[@]} - 1))}
  LAYERS=$(seq -s ' ' 0 $((NL - 1)))
else
  echo "error: SPLIT must be 'layer' or 'model'" >&2; exit 2
fi

# Everything was downloaded by slurm/setup.sh; never touch the network from compute nodes.
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

restarts=$(scontrol show job "$SLURM_JOB_ID" | grep -o 'Restarts=[0-9]*' | cut -d= -f2)
restarts=${restarts:-0}
echo "=== $(date) job $SLURM_JOB_ID task $i on $(hostname), restart $restarts/$MAX_RESTARTS"
echo "variant=$VARIANT layers=$LAYERS out=$OUT starts=1+$STARTS adam=$STEPS lr=$LR lbfgs=$LBFGS container=$CONTAINER"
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

# Run in the background and `wait`, so the traps fire immediately.
# shellcheck disable=SC2086
srun "${CONTAINER_CMD[@]}" bash -c 'source "$0/bin/activate" && exec python "$@"' "$VENV" \
  scripts/run.py --out "$OUT" --variants "$VARIANT" --layers $LAYERS --device cuda --no-collect \
  --max-length "$MAX_LENGTH" --n-random-starts "$STARTS" --steps "$STEPS" --lr "$LR" \
  --lbfgs-iters "$LBFGS" --log-every 50 $EXTRA &
wait $!
status=$?
echo "=== $(date) finished with status $status"
exit $status

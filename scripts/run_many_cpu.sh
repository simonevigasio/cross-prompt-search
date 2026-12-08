#!/bin/bash
# Small CPU version of the many-prompt experiment (~30-40 min on a 12-thread laptop CPU).
# From the repository root:
#
#   bash scripts/run_many_cpu.sh
#   .venv/bin/python scripts/peek_many.py results/many-cpu bn767-random
#   .venv/bin/python scripts/compare_many.py results/many results/many-cpu bn767-random
#
# Same prompts, noise and swaps as the full run (the swaps are picked by index from the 100
# of each prompt: 0 = nearest neighbour, 55 = random), so compare_many.py can match them
# with the cluster results one by one. It runs layer by layer, cheapest first, over all
# prompts, and every (prompt, layer) is saved when done: stopped by the time limit, it still
# leaves whole layers. Rerunning skips what is done. Measured on CPU: about 80 s per
# (prompt, layer) at layer 1 (2 swaps + control, 1 + 1 starts); deeper layers cost more
# (more blocks per iteration), so a 40-minute budget reaches about layer 3.
#
# Overridable: OUT MODEL PROMPTS LAYERS SWAPS STARTS MINUTES THREADS EXTRA PY RUNNER
# Cola DLM (cps/cola.py):  PY=.venv-cola/bin/python RUNNER=scripts/run_models.py MODEL=cola-dlm PROMPTS="0 1 2" \
#                          bash scripts/run_many_cpu.sh
set -uo pipefail
OUT=${OUT:-results/many-cpu}
MODEL=${MODEL:-bn767-random}
PROMPTS=${PROMPTS:-"0 10 19"}          # P = 6, 37, 64
LAYERS=${LAYERS:-"1 2 3 4 6 9 12"}
STARTS=${STARTS:-1}
MINUTES=${MINUTES:-40}
EXTRA=${EXTRA:-}
export OMP_NUM_THREADS=${THREADS:-$(nproc)} HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
PY=${PY:-.venv/bin/python}
RUNNER=${RUNNER:-scripts/run_many.py}
# Swap indices: 0 and 55 of the 100 swaps of run_many.py; run_models.py makes 10 and keeps all.
if [ "$RUNNER" = scripts/run_many.py ]; then SWAPS=${SWAPS:-"0 55"}; else SWAPS=${SWAPS:-}; fi
SWAP_ARGS=()
if [ -n "$SWAPS" ]; then read -r -a s <<< "$SWAPS"; SWAP_ARGS=(--swaps "${s[@]}"); fi

end=$(( $(date +%s) + MINUTES * 60 ))
mkdir -p "$OUT"
echo "=== $(date) $RUNNER $MODEL prompts [$PROMPTS] layers [$LAYERS] swaps [${SWAPS:-all}] 1+$STARTS starts, $MINUTES min -> $OUT"
for layer in $LAYERS; do
  left=$(( end - $(date +%s) ))
  if [ "$left" -le 30 ]; then echo "=== time is up before layer $layer"; break; fi
  # shellcheck disable=SC2086
  timeout "$left" "$PY" -u "$RUNNER" --out "$OUT" --model "$MODEL" --prompts $PROMPTS \
    --layers "$layer" "${SWAP_ARGS[@]}" --n-random-starts "$STARTS" --chunk 8 --check-chunk 8 --device cpu $EXTRA \
    2>&1 | grep -E --line-buffered "^==|done in|Error|Traceback|total"
  if [ "${PIPESTATUS[0]}" -eq 124 ]; then echo "=== time limit reached during layer $layer (finished results are kept)"; break; fi
done
echo "=== $(date) done; results in $OUT"

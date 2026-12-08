#!/bin/bash
# Merge all finished (model, prompt, layer) results, then draw the figures and the table.
# CPU only. From the repository root:
#
#   sbatch slurm/report_models.sh                 # or interactively:
#   srun --mem=16G --cpus-per-task=2 --time=00:30:00 bash slurm/report_models.sh
#
# OUT=results/many by default. Missing results are listed in the log, summary.json and table.md.
#
#SBATCH --job-name=cps-models-report
#SBATCH --output=logs/models_report_%j.out
#SBATCH --error=logs/models_report_%j.err
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:30:00
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-$(pwd)}/slurm/common.sh"
OUT=${OUT:-results/models}
in_container python scripts/collect_many.py "$OUT" --n-prompts "${N_PROMPTS:-5}"
in_container python scripts/report_many.py "$OUT"
echo "Results in $OUT: rows.csv, summary.json, table.md, *.png"

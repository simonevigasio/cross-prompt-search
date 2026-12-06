#!/bin/bash
# Collect all finished (model, layer) results into summary.json, then draw the figure and
# the markdown table. CPU only. From the repository root:
#
#   sbatch slurm/report.sh                     # or, interactively:
#   srun --mem=8G --cpus-per-task=2 --time=00:20:00 bash slurm/report.sh
#
# OUT=results/main by default. Missing layers are listed in the log and in summary.json.
#
#SBATCH --job-name=cps-report
#SBATCH --output=logs/cps_report_%j.out
#SBATCH --error=logs/cps_report_%j.err
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-$(pwd)}/slurm/common.sh"
OUT=${OUT:-results/main}
in_container python scripts/collect.py "$OUT"
in_container python scripts/report.py "$OUT"
echo "Figure: $OUT/residual_by_layer.png   Table: $OUT/table.md"

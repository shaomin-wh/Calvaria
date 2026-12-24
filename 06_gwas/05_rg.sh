#!/bin/bash
#SBATCH --job-name=skull_rg
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --array=1-276%55
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1

R=${SKULL_PROJECT:-$PWD}/gwas
PY=python3
L=${SKULL_PROJECT:-$PWD}/software/ldsc
REF=${SKULL_PROJECT:-$PWD}/inputs/ld_reference/GRCh38/results/ldscores/EUR
IFS=$'\t' read -r INDEX FIRST SECOND < <(awk -F '\t' -v n="$SLURM_ARRAY_TASK_ID" 'NR==n+1' "$R/02_data/01_prepared/pairs.tsv")
mkdir -p "$R/03_results/02_ldsc/rg"
OUT="$R/03_results/02_ldsc/rg/pair_$INDEX"
printf 'running\n' > "$OUT.status.txt"
if "$PY" "$L/ldsc.py" --rg "$R/02_data/05_ldsc/$FIRST.sumstats.gz,$R/02_data/05_ldsc/$SECOND.sumstats.gz" \
  --ref-ld-chr "$REF/" --w-ld-chr "$REF/" --out "$OUT"; then
  printf 'completed\n' > "$OUT.status.txt"
else
  printf 'ldsc_rg_failed; see logs/rg_%s_%s.err\n' "$SLURM_ARRAY_JOB_ID" "$SLURM_ARRAY_TASK_ID" > "$OUT.status.txt"
fi

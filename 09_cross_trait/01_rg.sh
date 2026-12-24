#!/bin/bash
#SBATCH --job-name=external_skull_rg
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
G=${SKULL_PROJECT:-$PWD}/gwas
R="$G/05_external_bone_brain_gwas"
PY=python3
L=${SKULL_PROJECT:-$PWD}/software/ldsc
REF=${SKULL_PROJECT:-$PWD}/inputs/ld_reference/GRCh38/results/ldscores/EUR
EXTERNAL=$("$PY" - "$R" "$SLURM_ARRAY_TASK_ID" <<'PY'
import csv,sys
print(list(csv.DictReader(open(sys.argv[1]+'/02_data/metadata/external_traits.csv')))[int(sys.argv[2])-1]['trait'])
PY
)
mkdir -p "$R/03_results/ldsc/$EXTERNAL"
while IFS=$'\t' read -r INDEX TRAIT REST; do
    OUT="$R/03_results/ldsc/$EXTERNAL/$TRAIT"
    if "$PY" "$L/ldsc.py" --rg "$G/02_data/05_ldsc/$TRAIT.sumstats.gz,$R/02_data/hm3/$EXTERNAL.sumstats.gz" \
        --ref-ld-chr "$REF/" --w-ld-chr "$REF/" --out "$OUT"; then
        echo completed > "$OUT.status.txt"
    else
        echo ldsc_failed > "$OUT.status.txt"
    fi
done < <(tail -n +2 "$G/02_data/01_prepared/traits.tsv")

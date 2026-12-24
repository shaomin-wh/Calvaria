#!/bin/bash
#SBATCH --job-name=skull_h2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --array=1-24%24
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1

R=${SKULL_PROJECT:-$PWD}/gwas
PY=python3
L=${SKULL_PROJECT:-$PWD}/software/ldsc
REF=${SKULL_PROJECT:-$PWD}/inputs/ld_reference/GRCh38/results/ldscores/EUR
HM3=${SKULL_PROJECT:-$PWD}/inputs/ld_reference/eur_w_ld_chr/w_hm3.snplist
TRAIT=$(awk -F '\t' -v n="$SLURM_ARRAY_TASK_ID" 'NR==n+1 {print $2}' "$R/02_data/01_prepared/traits.tsv")
mkdir -p "$R/02_data/05_ldsc" "$R/03_results/02_ldsc/h2"
OUT="$R/03_results/02_ldsc/h2/$TRAIT"
printf 'running\n' > "$OUT.status.txt"

if ! "$PY" "$L/munge_sumstats.py" --sumstats "$R/02_data/04_ldsc_input/$TRAIT.tsv" \
  --snp SNP --a1 A1 --a2 A2 --p P --N-col N --frq FRQ --signed-sumstats BETA,0 \
  --merge-alleles "$HM3" --out "$R/02_data/05_ldsc/$TRAIT"; then
  printf 'munge_failed; see logs/h2_%s_%s.err\n' "$SLURM_ARRAY_JOB_ID" "$SLURM_ARRAY_TASK_ID" > "$OUT.status.txt"
  exit 0
fi
if ! "$PY" - "$R" "$TRAIT" <<'PY'
from pathlib import Path
import sys
import numpy as np
import pandas as pd

root, trait = Path(sys.argv[1]), sys.argv[2]
original = pd.read_csv(root/f'02_data/04_ldsc_input/{trait}.tsv', sep='\t',
    usecols=['SNP','Z_ORIGINAL'], float_precision='round_trip').set_index('SNP').Z_ORIGINAL
path = root/f'02_data/05_ldsc/{trait}.sumstats.gz'
data = pd.read_csv(path, sep='\t')
keep = data.Z.notna()
magnitude = data.loc[keep,'SNP'].map(original).abs().to_numpy()
data.loc[keep,'Z'] = np.copysign(magnitude, data.loc[keep,'Z'].to_numpy())
data.to_csv(path, sep='\t', index=False, na_rep='NA', float_format='%.17g', compression='gzip')
PY
then
  printf 'restore_z_failed; see logs/h2_%s_%s.err\n' "$SLURM_ARRAY_JOB_ID" "$SLURM_ARRAY_TASK_ID" > "$OUT.status.txt"
  exit 0
fi
if "$PY" "$L/ldsc.py" --h2 "$R/02_data/05_ldsc/$TRAIT.sumstats.gz" \
  --ref-ld-chr "$REF/" --w-ld-chr "$REF/" --out "$OUT"; then
  printf 'completed\n' > "$OUT.status.txt"
else
  printf 'ldsc_h2_failed; see logs/h2_%s_%s.err\n' "$SLURM_ARRAY_JOB_ID" "$SLURM_ARRAY_TASK_ID" > "$OUT.status.txt"
fi

#!/bin/bash
#SBATCH --job-name=skull_step2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --array=1-22%11
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=10

ROOT=${SKULL_PROJECT:-$PWD}/gwas
CHR=$SLURM_ARRAY_TASK_ID
GENO="${SKULL_PROJECT:-$PWD}/inputs/genotypes/qc_for_step2/chr${CHR}.gwas"

PREP="$ROOT/02_data/01_prepared"
OUT="$ROOT/02_data/03_step2"
TRAITS=$(tail -n +2 "$PREP/traits.tsv" | cut -f2 | paste -sd, -)
mkdir -p "$OUT"

regenie --step 2 --bed "$GENO" --qt \
  --extract "$OUT/chr${CHR}_qc.snplist" \
  --phenoFile "$PREP/phenotypes.tsv" --phenoColList "$TRAITS" \
  --covarFile "$PREP/covariates.tsv" --covarColList "GeneticSex,Age,PC{1:20}" \
  --keep "$PREP/samples.keep" --pred "$ROOT/02_data/02_step1/fit_pred.list" \
  --threads 10 --strict --seed 20261110 --bsize 400 --minMAC 20 --gz \
  --out "$OUT/chr${CHR}"

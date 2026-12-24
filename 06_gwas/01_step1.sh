#!/bin/bash
#SBATCH --job-name=skull_step1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=10

ROOT=${SKULL_PROJECT:-$PWD}/gwas
GENO=${SKULL_PROJECT:-$PWD}/inputs/genotypes/merged_for_step1/ukbi_regenie_step1

PREP="$ROOT/02_data/01_prepared"
OUT="$ROOT/02_data/02_step1"
TRAITS=$(tail -n +2 "$PREP/traits.tsv" | cut -f2 | paste -sd, -)
mkdir -p "$OUT"

regenie --step 1 --bed "$GENO" --qt \
  --extract "$OUT/mac100.snplist" \
  --phenoFile "$PREP/phenotypes.tsv" --phenoColList "$TRAITS" \
  --covarFile "$PREP/covariates.tsv" --covarColList "GeneticSex,Age,PC{1:20}" \
  --keep "$PREP/samples.keep" --threads 10 --strict --seed 20261110 \
  --bsize 1000 --cv 5 --lowmem --keep-l0 --lowmem-prefix "$OUT/level0" \
  --out "$OUT/fit"

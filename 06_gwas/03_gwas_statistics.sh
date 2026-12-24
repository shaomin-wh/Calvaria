#!/bin/bash
#SBATCH --job-name=skull_collect
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --array=1-24%11
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1

python3 - <<'PY'

import os
_base = os.path.abspath(os.getenv("SKULL_PROJECT", "."))
from pathlib import Path
import gzip

import numpy as np
import pandas as pd
from scipy.stats import chi2

ROOT = Path(_base + '/gwas')
HM3 = Path(_base + '/inputs/ld_reference/GRCh38/data/hm3/rsid.coordinates.tsv')
trait = pd.read_csv(ROOT/'02_data/01_prepared/traits.tsv', sep='\t').iloc[int(os.environ['SLURM_ARRAY_TASK_ID'])-1].trait
out = ROOT/'03_results/01_gwas'
ldsc = ROOT/'02_data/04_ldsc_input'
summary = ROOT/'02_data/04_summary'
for folder in [out, out/'significant', ldsc, summary]:
    folder.mkdir(parents=True, exist_ok=True)

hm = pd.read_csv(HM3, sep='\t', dtype={'CHROM':str}).rename(columns={'POS':'BP', 'ID':'SNP'})
hm['CHR'] = pd.to_numeric(hm.CHROM.str.replace('chr', '', regex=False), errors='coerce')
hm = hm.loc[hm.CHR.between(1,22), ['CHR','BP','SNP']].drop_duplicates(['CHR','BP'], keep=False)
hm['CHR'] = hm.CHR.astype(int)

columns = ['CHROM','GENPOS','ID','ALLELE0','ALLELE1','A1FREQ','N','TEST','BETA','SE','CHISQ','LOG10P']
ordered = ['CHR','BP','ID','A1','A2','EAF','BETA','SE','N','CHISQ','LOG10P','P']
chisq, matched = [], []
tested = significant = 0
n_min, n_max = np.inf, -np.inf
header = True

with gzip.open(out/f'{trait}.tsv.gz', 'wt', compresslevel=5) as full, \
     gzip.open(out/'significant'/f'{trait}.tsv.gz', 'wt', compresslevel=5) as hits:
    for chromosome in range(1,23):
        source = ROOT/f'02_data/03_step2/chr{chromosome}_{trait}.regenie.gz'
        for x in pd.read_csv(source, sep=r'\s+', usecols=columns, chunksize=250000):
            valid = (x.TEST.eq('ADD') & np.isfinite(x[['BETA','SE','CHISQ','LOG10P']]).all(axis=1)
                     & x.SE.gt(0) & x.CHISQ.ge(0) & x.LOG10P.ge(0))
            x = x.loc[valid].rename(columns={'CHROM':'CHR','GENPOS':'BP','ALLELE1':'A1','ALLELE0':'A2','A1FREQ':'EAF'})
            exponent = -np.ceil(x.LOG10P.to_numpy()).astype(np.int64)
            mantissa = 10**(-x.LOG10P.to_numpy()-exponent)
            x['P'] = [f'{value:.8f}e{power}' for value,power in zip(mantissa,exponent)]
            x = x[ordered].sort_values(['CHR','BP'])
            selected = x.LOG10P.ge(-np.log10(5e-8))
            x.to_csv(full, sep='\t', index=False, header=header)
            x.loc[selected].to_csv(hits, sep='\t', index=False, header=header)
            header = False
            tested += len(x)
            significant += int(selected.sum())
            n_min = min(n_min, x.N.min())
            n_max = max(n_max, x.N.max())
            chisq.append(x.CHISQ.to_numpy())
            z = x.merge(hm.loc[hm.CHR.eq(chromosome)], on=['CHR','BP'])
            z = z.loc[~(z.CHR.eq(6) & z.BP.between(25000000,34000000))]
            z['Z_ORIGINAL'] = np.copysign(np.sqrt(z.CHISQ), z.BETA)
            z['P'] = np.power(10., -np.minimum(z.LOG10P, 300))
            matched.append(z[['SNP','A1','A2','BETA','P','N','EAF','Z_ORIGINAL']].rename(columns={'EAF':'FRQ'}))

z = pd.concat(matched, ignore_index=True).drop_duplicates('SNP', keep=False)
z.to_csv(ldsc/f'{trait}.tsv', sep='\t', index=False)
result = dict(trait=trait, N_min=int(n_min), N_max=int(n_max), tested_snps=tested,
              significant_snps=significant, HM3_matched=len(z),
              lambda_gc=float(np.median(np.concatenate(chisq))/chi2.ppf(.5,1)))
pd.DataFrame([result]).to_csv(summary/f'{trait}.csv', index=False)
print(result, flush=True)
PY

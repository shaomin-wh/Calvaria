#!/bin/bash
#SBATCH --job-name=skull_genetic_tables
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 - <<'PY'

import os
_base = os.path.abspath(os.getenv("SKULL_PROJECT", "."))
from pathlib import Path
from decimal import Decimal
import re
import numpy as np
import pandas as pd
from scipy.special import log_ndtr

R = Path(_base + '/gwas')
OUT = R/'03_results/03_tables'
OUT.mkdir(parents=True, exist_ok=True)
traits = pd.read_csv(R/'02_data/01_prepared/traits.tsv', sep='\t')
pairs = pd.read_csv(R/'02_data/01_prepared/pairs.tsv', sep='\t')

def estimate(text, label):
    match = re.search(r'^'+re.escape(label)+r':\s*(\S+)\s*\(([^)]+)\)', text, re.M)
    try:
        return tuple(map(float, match.groups())) if match else (np.nan, np.nan)
    except ValueError:
        return np.nan, np.nan

def scalar(text, label):
    match = re.search(r'^'+re.escape(label)+r':\s*(\S+)', text, re.M)
    try:
        return float(match.group(1)) if match else np.nan
    except ValueError:
        return np.nan

def scientific(logp):
    if not np.isfinite(logp):
        return np.nan
    exponent = int(np.floor(logp))
    return f'{Decimal(str(10**(logp-exponent))).scaleb(exponent):.6e}'

def normal_logp(z):
    return (np.log(2)+log_ndtr(-abs(z)))/np.log(10)

def load_result(prefix):
    status_path = prefix.with_suffix('.status.txt')
    status = status_path.read_text().strip() if status_path.exists() else 'not_run'
    path = prefix.with_suffix('.log')
    text = path.read_text() if path.exists() else ''
    messages = [line.strip() for line in text.splitlines()
                if re.search(r'WARNING|ERROR|Error:|Error\b', line)]
    return status, text, '; '.join(messages[-3:])

heritability = []
for row in traits.to_dict('records'):
    trait = row['trait']
    summary = R/f'02_data/04_summary/{trait}.csv'
    base = pd.read_csv(summary).iloc[0].to_dict() if summary.exists() else {'trait':trait}
    base.update({k:row[k] for k in ['region','region_label','metric','metric_label','unit']})
    state, text, warning = load_result(R/f'03_results/02_ldsc/h2/{trait}')
    h2, se = estimate(text, 'Total Observed scale h2') if state == 'completed' else (np.nan,np.nan)
    intercept, intercept_se = estimate(text, 'Intercept') if state == 'completed' else (np.nan,np.nan)
    ratio, ratio_se = estimate(text, 'Ratio') if state == 'completed' else (np.nan,np.nan)
    z = h2/se if np.isfinite(se) and se > 0 else np.nan
    logp = normal_logp(z)
    ok = np.isfinite(h2) and np.isfinite(se) and se > 0
    base.update(h2=h2, h2_se=se, h2_ci_low=h2-1.96*se, h2_ci_high=h2+1.96*se,
        h2_z=z, h2_p=scientific(logp), h2_log10_p=logp,
        h2_p_method='two-sided normal Wald approximation: h2/SE',
        intercept=intercept, intercept_se=intercept_se,
        ldsc_lambda_gc=scalar(text,'Lambda GC') if state == 'completed' else np.nan,
        mean_chisq=scalar(text,'Mean Chi^2') if state == 'completed' else np.nan,
        ratio=ratio, ratio_se=ratio_se, low_h2_precision=bool(ok and z < 4),
        status='ok' if ok else 'not_estimable' if state == 'completed' else state.split(';')[0],
        reason=warning if ok else warning or (state if state != 'completed' else 'LDSC did not return a finite h2 and positive SE'))
    heritability.append(base)
h = pd.DataFrame(heritability)
h.to_csv(OUT/'heritability.csv', index=False, na_rep='NA')

correlations = []
for row in pairs.to_dict('records'):
    state, text, warning = load_result(R/f"03_results/02_ldsc/rg/pair_{row['index']}")
    rg, se = estimate(text,'Genetic Correlation') if state == 'completed' else (np.nan,np.nan)
    z = scalar(text,'Z-score') if state == 'completed' else np.nan
    logp = normal_logp(z)
    printed = re.search(r'^P:\s*(\S+)',text,re.M)
    if state == 'completed' and printed:
        value = Decimal(printed.group(1))
        if value.is_finite() and value > 0:
            logp = float(value.log10())
    ok = np.isfinite(rg) and np.isfinite(se) and se > 0 and np.isfinite(logp)
    covariance = text.split('Genetic Covariance',1)[-1]
    gcov_intercept, gcov_intercept_se = estimate(covariance,'Intercept') if state == 'completed' else (np.nan,np.nan)
    row.update(rg=rg, se=se, ci_low=rg-1.96*se, ci_high=rg+1.96*se, z=z,
        p=scientific(logp), log10_p=logp,
        gcov_intercept=gcov_intercept, gcov_intercept_se=gcov_intercept_se,
        n_tests_in_family=len(pairs),
        status='ok' if ok else 'not_estimable' if state == 'completed' else state.split(';')[0],
        reason=warning if ok else warning or (state if state != 'completed' else 'LDSC did not return a finite rg, positive SE and P'))
    correlations.append(row)
g = pd.DataFrame(correlations)
valid = g.status.eq('ok') & np.isfinite(g.log10_p)
selected = g.loc[valid].sort_values('log10_p').index
values = g.loc[selected,'log10_p'].to_numpy()
g.loc[selected,'log10_p_bonferroni'] = np.minimum(0,values+np.log10(len(pairs)))
g.loc[selected,'log10_p_fdr'] = np.minimum(0,np.minimum.accumulate(
    (values+np.log10(len(pairs)/np.arange(1,len(values)+1)))[::-1])[::-1])
for correction in ['bonferroni','fdr']:
    g['p_'+correction] = g['log10_p_'+correction].map(scientific)
g.to_csv(OUT/'genetic_correlations.csv',index=False,na_rep='NA')
PY

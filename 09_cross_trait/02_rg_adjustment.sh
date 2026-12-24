#!/bin/bash
#SBATCH --job-name=external_rg_tables
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
R=${SKULL_PROJECT:-$PWD}/gwas/05_external_bone_brain_gwas
PY=python3
"$PY" - "$R" <<'PY'
from pathlib import Path
import sys,re,math,numpy as np,pandas as pd
from scipy.stats import norm
r=Path(sys.argv[1]); g=r.parent
external=pd.read_csv(r/'02_data/metadata/external_traits.csv',dtype={'field':str})
skull=pd.read_csv(g/'02_data/01_prepared/traits.tsv',sep='\t')
rows=[]
for ext in external.to_dict('records'):
 for t in skull.to_dict('records'):
    p=r/f'03_results/ldsc/{ext["trait"]}/{t["trait"]}.log'
    out=dict(domain=ext['domain'],external_trait=ext['trait'],external_feature=ext['feature'],external_name=ext['label'],external_group=ext['group'],skull_trait=t['trait'],skull_region=t['region'],skull_metric=t['metric'],status='not_computed',log_p=np.nan,rg=np.nan,se=np.nan)
    if p.exists():
        text=p.read_text(); match=re.search(r'Genetic Correlation: ([-\d.e+]+) \(([-\d.e+]+)\)\nZ-score: ([-\d.e+]+)',text)
        if match:
            rg,se,z=map(float,match.groups())
            h2=re.findall(r'Total Observed scale h2: ([-\d.e+]+) \(([-\d.e+]+)\)',text)
            ints=re.findall(r'Intercept: ([-\d.e+]+) \(([-\d.e+]+)\)',text)
            n=re.findall(r'([0-9]+) SNPs with valid alleles\.',text)
            out.update(rg=rg,se=se,ci_low=rg-1.96*se,ci_high=rg+1.96*se,z=z,log_p=math.log(2)+norm.logsf(abs(z)),status='completed',n_snps=int(n[-1]) if n else np.nan,
                skull_h2=float(h2[0][0]),skull_h2_se=float(h2[0][1]),external_h2=float(h2[1][0]),external_h2_se=float(h2[1][1]),
                skull_intercept=float(ints[0][0]),skull_intercept_se=float(ints[0][1]),external_intercept=float(ints[1][0]),external_intercept_se=float(ints[1][1]),gcov_intercept=float(ints[2][0]),gcov_intercept_se=float(ints[2][1]))
        else:
            out['status']='not_estimable' if 'Genetic Correlation: nan' in text else 'ldsc_failed'
            errors=[s for s in text.splitlines() if 'Error' in s or 'WARNING' in s]
            out['reason']='; '.join(errors[-2:])
    rows.append(out)
d=pd.DataFrame(rows)
for _,idx in d.groupby(['domain','skull_trait']).groups.items():
    valid=d.loc[idx,'log_p'].dropna().sort_values();m=len(idx)
    d.loc[valid.index,'log_p_bonferroni']=np.minimum(0,valid+np.log(m))
    q=valid.to_numpy()+np.log(m/np.arange(1,len(valid)+1))
    d.loc[valid.index,'log_p_fdr']=np.minimum(0,np.minimum.accumulate(q[::-1])[::-1])
def scientific(lp):
    if pd.isna(lp):return ''
    exponent=math.floor(lp/math.log(10));mantissa=math.exp(lp-exponent*math.log(10))
    return f'{mantissa:.8f}e{exponent:+d}'
for column in ['p','p_bonferroni','p_fdr']:
    d[column]=d['log_'+column].map(scientific)
d['significant_bonferroni']=d.log_p_bonferroni<np.log(.05)
d['significant_fdr']=d.log_p_fdr<np.log(.05)
main=r/'03_results/02_main_tables';extra=r/'03_results/03_supplementary';main.mkdir(exist_ok=True);extra.mkdir(exist_ok=True)
d.to_csv(main/'all_genetic_correlations.csv',index=False,float_format='%.10g')
PY

#!/usr/bin/env python3

import os

_base = os.path.abspath(os.getenv("SKULL_PROJECT", "."))

from pathlib import Path
import re, math
import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(_base + "/gwas/12_disease_expansion")
(ROOT / "03_results/02_main_tables").mkdir(parents=True, exist_ok=True)
ext = pd.read_csv(ROOT / "02_data/metadata/external_traits.csv").query("status=='download_ready'")
skull = pd.read_csv(ROOT.parent / "02_data/01_prepared/traits.tsv", sep="\t")
meta = pd.read_csv(ROOT / "02_data/metadata/analysis_traits.csv").set_index("trait")
main = ROOT / "03_results/02_main_tables"
extra = ROOT / "03_results/03_supplementary"


def scientific(lp):
    if pd.isna(lp):
        return ""
    exponent = math.floor(lp / math.log(10))
    return f"{math.exp(lp - exponent * math.log(10)):.8f}e{exponent:+d}"


def correction(d, groups):
    for _, idx in d.groupby(groups).groups.items():
        valid = d.loc[idx, "log_p"].dropna().sort_values()
        m = len(idx)
        d.loc[valid.index, "log_p_bonferroni"] = np.minimum(0, valid + np.log(m))
        q = valid.to_numpy() + np.log(m / np.arange(1, len(valid) + 1))
        d.loc[valid.index, "log_p_fdr"] = np.minimum(0, np.minimum.accumulate(q[::-1])[::-1])
    for c in ["p", "p_bonferroni", "p_fdr"]:
        d[c] = d["log_" + c].map(scientific)
    return d


rows = []
for e in ext.itertuples():
    for s in skull.itertuples():
        out = dict(
            external_trait=e.trait,
            external_name=e.phenotype,
            domain=e.domain,
            skull_trait=s.trait,
            region=s.region,
            metric=s.metric,
            source=e.source,
            paper_match=e.paper_match,
            overlap_with_ukb=e.overlap_with_ukb,
            status="not_computed",
            log_p=np.nan,
            rg=np.nan,
            se=np.nan,
        )
        file = ROOT / f"03_results/01_ldsc_logs/{e.trait}__{s.trait}.log"
        if file.exists():
            txt = file.read_text()
            rg = re.search(r"Genetic Correlation: (\S+) \((\S+)\)\nZ-score: (\S+)", txt)
            if rg:
                b, se, z = map(float, rg.groups())
                h2 = re.findall(r"Total Observed scale h2: ([-\d.e+]+) \(([-\d.e+]+)\)", txt)
                ints = re.findall(r"Intercept: ([-\d.e+]+) \(([-\d.e+]+)\)", txt)
                n = re.findall(r"(\d+) SNPs with valid alleles\.", txt)
                finite = np.isfinite([b, se, z]).all()
                out.update(
                    status="completed" if finite else "not_estimable",
                    rg=b,
                    se=se,
                    ci_lower=b - 1.96 * se,
                    ci_upper=b + 1.96 * se,
                    log_p=math.log(2) + norm.logsf(abs(z)) if finite else np.nan,
                    n_snps=int(n[-1]),
                    skull_h2=float(h2[0][0]),
                    skull_h2_se=float(h2[0][1]),
                    external_h2=float(h2[1][0]),
                    external_h2_se=float(h2[1][1]),
                    skull_intercept=float(ints[0][0]),
                    skull_intercept_se=float(ints[0][1]),
                    external_intercept=float(ints[1][0]),
                    external_intercept_se=float(ints[1][1]),
                    gcov_intercept=float(ints[2][0]),
                    gcov_intercept_se=float(ints[2][1]),
                )
            else:
                out["status"] = "not_estimable" if "Genetic Correlation: nan" in txt else "ldsc_failed"
                out["reason"] = "; ".join(
                    [x for x in txt.splitlines() if "Error" in x or "WARNING" in x][-2:]
                )
        rows.append(out)
rg = correction(pd.DataFrame(rows), ["skull_trait", "domain"])
rg.to_csv(main / "all_genetic_correlations.csv", index=False, float_format="%.10g")

results = []
for e in ext.itertuples():
    for s in skull.itertuples():
        file = extra / f"mr_parts/{e.trait}__{s.trait}_MR.csv"
        r = pd.read_csv(file) if file.exists() else pd.DataFrame()
        for direction in ["skull_to_external", "external_to_skull"]:
            found = r[(r.skull_trait == s.trait) & (r.direction == direction)] if len(r) else r
            out = (
                found.iloc[0].to_dict()
                if len(found)
                else dict(
                    skull_trait=s.trait,
                    external_trait=e.trait,
                    direction=direction,
                    exposure=s.trait if direction == "skull_to_external" else e.trait,
                    outcome=e.trait if direction == "skull_to_external" else s.trait,
                    status="not_computed",
                    b=np.nan,
                    se=np.nan,
                    ci_lower=np.nan,
                    ci_upper=np.nan,
                    pval=np.nan,
                )
            )
            out.update(
                external_name=e.phenotype,
                domain=e.domain,
                source=e.source,
                paper_match=e.paper_match,
                overlap_with_ukb=e.overlap_with_ukb,
                region=s.region,
                metric=s.metric,
            )
            results.append(out)
r = pd.DataFrame(results)
r["log_p"] = np.log(r.pval.where(r.pval > 0))
zero = r.pval.eq(0) & r.se.gt(0)
r.loc[zero, "log_p"] = math.log(2) + norm.logsf(np.abs(r.loc[zero, "b"] / r.loc[zero, "se"]))
r = correction(r, ["skull_trait", "domain", "direction"])

r["exposure_unit"] = r.exposure.map(
    lambda t: "log_odds" if meta.loc[t, "effect_scale"] == "log_odds" else meta.loc[t, "unit"]
)
r["outcome_unit"] = r.outcome.map(
    lambda t: "log_odds" if meta.loc[t, "effect_scale"] == "log_odds" else meta.loc[t, "unit"]
)
binary = r.outcome_unit.eq("log_odds")
for src, dest in [("b", "OR"), ("ci_lower", "OR_ci_lower"), ("ci_upper", "OR_ci_upper")]:
    r.loc[binary, dest] = np.exp(r.loc[binary, src])
r = r.drop(columns="pval")
r.to_csv(main / "all_bidirectional_MR.csv", index=False, float_format="%.10g")
for suffix in ["MR_methods", "heterogeneity", "pleiotropy", "leave_one_out"]:
    files = list((extra / "mr_parts").glob(f"*_{suffix}.csv"))
    parts = []
    for file in files:
        if file.stat().st_size:
            parts.append(pd.read_csv(file))
    if parts:
        d = pd.concat(parts, ignore_index=True)
        for c in [c for c in d if c in ["pval", "p", "Q_pval"]]:
            d[c] = d[c].map(
                lambda p: scientific(math.log(p)) if pd.notna(p) and p > 0 else ("<1e-300" if p == 0 else "")
            )
        d.to_csv(extra / f"all_{suffix}.csv", index=False, float_format="%.10g")
print("rg", rg.status.value_counts().to_dict())
print("MR", r.status.value_counts().to_dict())

#!/usr/bin/env python3

import os

_base = os.path.abspath(os.getenv("SKULL_PROJECT", "."))

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(_base + "/gwas/11_ukb_ppp")
PARTS = ROOT / "03_results/03_supplementary/protein_parts"
OUT = ROOT / "03_results/02_main_tables"
SUPP = ROOT / "03_results/03_supplementary"
META = ROOT / "02_data/metadata"


def p_text(logp):

    if not np.isfinite(logp):
        return ""
    exponent = int(np.ceil(logp))
    return f"{10 ** (exponent - logp):.8f}e{-exponent:+d}"


def combine(name):
    return pd.concat(
        [pd.read_csv(path, dtype={"pval": str}) for path in sorted(PARTS.glob(f"*/{name}.csv.gz"))],
        ignore_index=True,
    )


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    proteins = pd.read_csv(META / "selected_eur_files.csv")
    traits = pd.read_csv(ROOT.parent / "10_colocalization/02_data/metadata/analysis_traits.csv")
    traits = traits.loc[traits.domain.eq("skull")]
    pairs = proteins[["protein", "approved_symbol"]].merge(
        traits[["trait"]].rename(columns={"trait": "skull_trait"}), how="cross"
    )
    mr = combine("MR")
    mr = pairs.merge(mr.drop(columns=["approved_symbol"]), on=["protein", "skull_trait"], how="left")
    mr["status"] = mr.status.fillna("task_not_completed")
    mr["b_outcome_sd"] = mr.b / mr.outcome_sdY
    mr["ci_lower_outcome_sd"] = mr.ci_lower / mr.outcome_sdY
    mr["ci_upper_outcome_sd"] = mr.ci_upper / mr.outcome_sdY

    family_n = len(proteins)
    mr["LOG10P_bonferroni"] = np.maximum(0, mr.LOG10P - np.log10(family_n))
    mr["LOG10P_fdr"] = np.nan
    for _, group in mr.groupby("skull_trait", sort=False):
        ranked = group.loc[group.LOG10P.notna()].sort_values("LOG10P", ascending=False)
        adjusted = ranked.LOG10P.to_numpy() - np.log10(family_n / np.arange(1, len(ranked) + 1))
        mr.loc[ranked.index, "LOG10P_fdr"] = np.maximum(0, np.maximum.accumulate(adjusted[::-1])[::-1])
    for suffix in ["", "_bonferroni", "_fdr"]:
        mr[f"p{suffix}"] = mr[f"LOG10P{suffix}"].map(p_text)
    mr["family_n"] = family_n
    mr.to_csv(OUT / "01_cis_MR_all_pairs.csv", index=False, float_format="%.10g")

    coloc = combine("coloc")
    coloc.to_csv(SUPP / "coloc_all_priors.csv.gz", index=False, float_format="%.10g")

    default = coloc.loc[coloc.requested_p12.eq(1e-5) | coloc.requested_p12.isna()].copy()
    minimum = coloc.groupby(["protein", "skull_trait"]).PPH4.min().rename("PPH4_min_across_priors")
    default = default.merge(minimum, on=["protein", "skull_trait"], how="left")
    default = pairs.merge(default, on=["protein", "skull_trait"], how="left")
    default["status"] = default.status.fillna("task_not_completed")
    default["supported_all_priors"] = (
        default.PPH4_min_across_priors.gt(0.8)
        & default.overlap_pass.eq(True)
        & default.protein_lead_retained.eq(True)
    )
    default.to_csv(OUT / "02_colocalization_all_pairs.csv", index=False, float_format="%.10g")

    linked = mr.merge(
        default.drop(columns=["approved_symbol"]), on=["protein", "skull_trait"], suffixes=("_MR", "_coloc")
    )
    linked["MR_bonferroni_significant"] = linked.LOG10P_bonferroni.gt(-np.log10(0.05))
    linked["MR_and_coloc_supported"] = linked.MR_bonferroni_significant & linked.supported_all_priors
    linked.to_csv(OUT / "03_MR_colocalization_evidence.csv", index=False, float_format="%.10g")

    strong = (
        default.common_protein_max_log10p.gt(-np.log10(5e-8))
        & default.common_skull_max_log10p.gt(-np.log10(5e-8))
        & default.overlap_pass.eq(True)
        & default.protein_lead_retained.eq(True)
        & default.skull_lead_retained.eq(True)
    )
    default.loc[strong].to_csv(
        SUPP / "strong_both_for_multisignal_followup.csv", index=False, float_format="%.10g"
    )


if __name__ == "__main__":
    main()

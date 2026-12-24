#!/usr/bin/env python3

import os

_base = os.path.abspath(os.getenv("SKULL_PROJECT", "."))

from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(os.environ.get("COLOC_ROOT", _base + "/gwas/10_colocalization"))
META = ROOT / "02_data/metadata"
OUT = ROOT / "03_results/01_main_tables"
OUT.mkdir(parents=True, exist_ok=True)
keys = ["skull_trait", "external_trait"]
pairs = pd.read_csv(META / "all_trait_pairs.csv")
regions = pd.read_csv(META / "regions_to_run.tsv", sep="\t")
parts = []
for rid in regions.region_id:
    path = ROOT / "03_results/02_regions" / rid / "coloc_abf.csv.gz"
    if path.exists():
        parts.append(pd.read_csv(path))
all_results = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
required = [
    "region_id",
    *keys,
    "requested_p12",
    "status",
    "index_snp_retained",
    "index_snp",
    "PP.H4.abf",
    "supported_pph4_0_8",
    "supported_pph4_0_9",
]
all_results = all_results.reindex(columns=list(dict.fromkeys([*all_results.columns, *required])))
all_results.to_csv(OUT / "all_regions_all_priors.csv.gz", index=False, float_format="%.10e")

main = all_results.loc[np.isclose(all_results.requested_p12.fillna(1e-5), 1e-5, atol=1e-12)].copy()
main.to_csv(OUT / "all_regions_default_prior.csv.gz", index=False, float_format="%.10e")
summary = []
for (a, b), group in main.groupby(keys, sort=False):
    eligible = group.loc[
        group.status.eq("completed") & group.index_snp_retained.eq(True) & group["PP.H4.abf"].notna()
    ]
    best = eligible.loc[eligible["PP.H4.abf"].idxmax()] if len(eligible) else None
    good = group.supported_pph4_0_8.eq(True)
    selected = group.loc[good]
    summary.append(
        dict(
            skull_trait=a,
            external_trait=b,
            n_windows_returned=len(group),
            n_eligible_windows=len(eligible),
            n_low_overlap=int(group.status.eq("low_overlap").sum()),
            n_failed=int(group.status.eq("failed").sum()),
            n_supporting_windows_pph4_0_8=int(good.sum()),
            n_supporting_windows_pph4_0_9=int(group.supported_pph4_0_9.eq(True).sum()),
            max_PPH4=eligible["PP.H4.abf"].max(),
            max_PPH4_any_coverage=group["PP.H4.abf"].max(),
            best_region_id=best.region_id if best is not None else "",
            best_index_snp=best.index_snp if best is not None else "",
            supporting_index_snps=";".join(selected.index_snp.astype(str)),
            supporting_region_ids=";".join(selected.region_id.astype(str)),
        )
    )
summary_columns = [
    *keys,
    "n_windows_returned",
    "n_eligible_windows",
    "n_low_overlap",
    "n_failed",
    "n_supporting_windows_pph4_0_8",
    "n_supporting_windows_pph4_0_9",
    "max_PPH4",
    "max_PPH4_any_coverage",
    "best_region_id",
    "best_index_snp",
    "supporting_index_snps",
    "supporting_region_ids",
]
summary = pairs.merge(pd.DataFrame(summary, columns=summary_columns), on=keys, how="left")
summary["n_expected_windows"] = (
    summary.skull_trait.map(regions.groupby("skull_trait").size()).fillna(0).astype(int)
)
count_cols = [c for c in summary if c.startswith("n_")]
summary[count_cols] = summary[count_cols].fillna(0).astype(int)
summary["status"] = np.select(
    [
        summary.n_expected_windows.eq(0),
        summary.n_windows_returned.lt(summary.n_expected_windows),
        summary.n_failed.gt(0),
        summary.n_eligible_windows.eq(0),
    ],
    ["no_skull_gws_lead", "incomplete", "completed_with_failed_windows", "no_eligible_window"],
    default="completed",
)
summary.to_csv(OUT / "all_6000_trait_pairs.csv", index=False, float_format="%.10e")
for domain in ["dxa", "brain_structure"]:
    summary.loc[summary.domain.eq(domain)].to_csv(
        OUT / f"{domain}_trait_pairs.csv", index=False, float_format="%.10e"
    )

candidates = main.loc[main.supported_pph4_0_8.eq(True)].copy()
sensitivity = (
    all_results.groupby(["region_id", *keys])["PP.H4.abf"]
    .agg(min_PPH4_across_priors="min", max_PPH4_across_priors="max")
    .reset_index()
)
candidates = candidates.merge(sensitivity, on=["region_id", *keys], how="left")
candidates["PPH4_gt_0_8_all_priors"] = candidates.min_PPH4_across_priors.gt(0.8)
candidates.to_csv(OUT / "candidates_PPH4_gt_0_8.csv", index=False, float_format="%.10e")
print(
    "Regional comparisons",
    len(main),
    "all pairs",
    len(summary),
    "supported windows",
    len(candidates),
    flush=True,
)
print(summary.status.value_counts().to_string(), flush=True)

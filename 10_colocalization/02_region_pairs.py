#!/usr/bin/env python3

import os

_base = os.path.abspath(os.getenv("SKULL_PROJECT", "."))

from pathlib import Path
import pandas as pd

ROOT = Path(os.environ.get("COLOC_ROOT", _base + "/gwas/10_colocalization"))
META = ROOT / "02_data/metadata"

traits = pd.read_csv(META / "analysis_traits.csv")
skull = traits.loc[traits.domain.eq("skull")]
external = traits.loc[~traits.domain.eq("skull")]

pairs = (
    skull[["trait"]]
    .rename(columns={"trait": "skull_trait"})
    .merge(
        external[["trait", "domain", "label", "group"]].rename(columns={"trait": "external_trait"}),
        how="cross",
    )
)
pairs.to_csv(META / "all_trait_pairs.csv", index=False)
regions = pd.concat([pd.read_csv(META / "leads" / f"{t}.csv") for t in skull.trait], ignore_index=True)
regions = regions.rename(columns={"trait": "skull_trait", "SNP": "lead_snp"})
regions.to_csv(META / "regions_to_run.tsv", sep="\t", index=False)

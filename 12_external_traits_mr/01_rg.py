#!/usr/bin/env python3

import os

_base = os.path.abspath(os.getenv("SKULL_PROJECT", "."))

from pathlib import Path
import pandas as pd
import subprocess, sys

ROOT = Path(_base + "/gwas/12_disease_expansion")
(ROOT / "03_results/01_ldsc_logs").mkdir(parents=True, exist_ok=True)
OLD = ROOT.parent

i = int(sys.argv[1]) - 1
external = pd.read_csv(ROOT / "02_data/metadata/external_traits.csv").query("status=='download_ready'")
skull = pd.read_csv(OLD / "02_data/01_prepared/traits.tsv", sep="\t")
row = external.iloc[i // len(skull)]
t = skull.iloc[i % len(skull)].trait
prefix = ROOT / f"03_results/01_ldsc_logs/{row.trait}__{t}"
print(row.trait, t, flush=True)
subprocess.run(
    [
        "python3",
        _base + "/software/ldsc/ldsc.py",
        "--rg",
        f"{OLD}/02_data/05_ldsc/{t}.sumstats.gz,{ROOT}/02_data/hm3/{row.trait}.sumstats.gz",
        "--ref-ld-chr",
        _base + "/inputs/ld_reference/GRCh38/results/ldscores/EUR/",
        "--w-ld-chr",
        _base + "/inputs/ld_reference/GRCh38/results/ldscores/EUR/",
        "--out",
        str(prefix),
    ],
    check=True,
)

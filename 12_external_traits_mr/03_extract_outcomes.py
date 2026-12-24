#!/usr/bin/env python3

import os

_base = os.path.abspath(os.getenv("SKULL_PROJECT", "."))

from pathlib import Path
import sys
import pandas as pd

ROOT = Path(_base + "/gwas/12_disease_expansion")
(ROOT / "02_data/mr_pairs").mkdir(parents=True, exist_ok=True)
meta = pd.read_csv(ROOT / "02_data/metadata/analysis_traits.csv")
t = meta.iloc[int(sys.argv[1]) - 1].trait
snps = set()

for file in (ROOT / "02_data/instruments").glob("*.tsv"):
    snps.update(pd.read_csv(file, sep="\t").SNP)
parts = []
for d in pd.read_csv(ROOT / f"02_data/normalized/{t}.tsv.gz", sep="\t", chunksize=500000):
    parts.append(d[d.SNP.isin(snps)])
x = pd.concat(parts, ignore_index=True).drop_duplicates("SNP")
x.to_csv(ROOT / f"02_data/mr_pairs/{t}.tsv", sep="\t", index=False, float_format="%.12g")
print(t, "available outcome SNPs", len(x), flush=True)

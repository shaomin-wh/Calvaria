#!/usr/bin/env python3

import os

_base = os.path.abspath(os.getenv("SKULL_PROJECT", "."))

from pathlib import Path
import sys, subprocess
import numpy as np
import pandas as pd

ROOT = Path(_base + "/gwas/12_disease_expansion")
(ROOT / "02_data/instruments").mkdir(parents=True, exist_ok=True)
(ROOT / "02_data/clump").mkdir(parents=True, exist_ok=True)
t = pd.read_csv(ROOT / "02_data/metadata/analysis_traits.csv").iloc[int(sys.argv[1]) - 1].trait
parts = []
for d in pd.read_csv(ROOT / f"02_data/normalized/{t}.tsv.gz", sep="\t", chunksize=500000):
    d["F"] = (d.BETA / d.SE) ** 2

    a = np.minimum(d.A1, d.A2) + np.maximum(d.A1, d.A2)
    d = d[
        (d.LOG10P > -np.log10(5e-8))
        & (d.F > 10)
        & ~a.isin(["AT", "CG"])
        & (d.EAF.isna() | d.EAF.between(0.01, 0.99))
    ]
    d["P"] = d.P.clip(lower=np.nextafter(0.0, 1.0))
    parts.append(d)
x = pd.concat(parts, ignore_index=True).drop_duplicates("SNP")
x.to_csv(ROOT / f"02_data/instruments/{t}_candidates.tsv.gz", sep="\t", index=False, float_format="%.12g")
selected = []
for chrom, d in x.groupby("CHR"):
    prefix = ROOT / f"02_data/clump/{t}_chr{int(chrom)}"
    d[["SNP", "P"]].to_csv(str(prefix) + ".input", sep="\t", index=False, float_format="%.12g")
    subprocess.run(
        [
            _base + "/software/bin/plink",
            "--bfile",
            _base + f"/inputs/ld_reference/1000G_EUR_Phase3_plink/1000G.EUR.QC.{int(chrom)}",
            "--clump",
            str(prefix) + ".input",
            "--clump-p1",
            "5e-8",
            "--clump-p2",
            "5e-8",
            "--clump-r2",
            "0.001",
            "--clump-kb",
            "10000",
            "--maf",
            "0.01",
            "--threads",
            "4",
            "--out",
            str(prefix),
        ],
        check=True,
    )
    file = Path(str(prefix) + ".clumped")
    if file.exists():
        selected.extend(pd.read_csv(file, sep=r"\s+").SNP.tolist())
x[x.SNP.isin(selected)].to_csv(
    ROOT / f"02_data/instruments/{t}.tsv", sep="\t", index=False, float_format="%.12g"
)
print(t, "candidates", len(x), "independent instruments", len(selected), flush=True)

#!/usr/bin/env python3

import os

_base = os.path.abspath(os.getenv("SKULL_PROJECT", "."))

import argparse
import math

import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import log_ndtr

ROOT = Path(os.environ.get("COLOC_ROOT", _base + "/gwas/10_colocalization"))
DATA = ROOT / "02_data"
META = DATA / "metadata"
LD = Path(_base + "/inputs/ld_reference/1000G_EUR_Phase3_plink")
PLINK = _base + "/software/bin/plink"
P_THRESHOLD = 5e-8
WINDOW = 250000


def scientific_p(log10p):

    exponent = math.floor(-log10p)
    return f"{10 ** (-log10p - exponent):.10f}e{exponent:+d}"


def prepare(index):
    manifest = pd.read_csv(META / "analysis_traits.csv")
    row = manifest.loc[manifest.domain.eq("skull")].reset_index(drop=True).iloc[index]
    work = DATA / "lead_clump" / row.trait
    out = META / "leads"
    work.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)

    parts = []
    columns = ["CHR", "BP", "SNP", "BETA", "SE", "LOG10P"]
    for chunk in pd.read_csv(row.normalized_path, sep="\t", usecols=columns, chunksize=200000):
        parts.append(chunk.loc[chunk.LOG10P.ge(-np.log10(P_THRESHOLD))].copy())
    candidates = pd.concat(parts, ignore_index=True)
    candidates["LOG10P_Z"] = -(np.log(2.0) + log_ndtr(-abs(candidates.BETA / candidates.SE))) / np.log(10.0)
    candidates["P"] = candidates.LOG10P_Z.map(scientific_p)

    candidates["P_clump"] = 10.0 ** -candidates.LOG10P_Z.clip(upper=300.0)
    candidates = candidates.sort_values("LOG10P", ascending=False, kind="stable")
    candidates.to_csv(work / "candidates.csv.gz", index=False, float_format="%.12e")
    print(row.trait, "genome-wide significant candidates", len(candidates), flush=True)

    selected = []
    for chromosome, group in candidates.groupby("CHR", sort=True):
        prefix = work / f"chr{int(chromosome)}"
        clump_input = prefix.with_suffix(".input.tsv")
        group[["SNP", "P_clump"]].rename(columns={"P_clump": "P"}).to_csv(
            clump_input, sep="\t", index=False, float_format="%.12e"
        )
        result = prefix.with_suffix(".clumped")
        result.unlink(missing_ok=True)
        subprocess.run(
            [
                PLINK,
                "--bfile",
                str(LD / f"1000G.EUR.QC.{int(chromosome)}"),
                "--clump",
                str(clump_input),
                "--clump-p1",
                str(P_THRESHOLD),
                "--clump-p2",
                str(P_THRESHOLD),
                "--clump-r2",
                "0.1",
                "--clump-kb",
                "1000",
                "--maf",
                "0.01",
                "--threads",
                "2",
                "--out",
                str(prefix),
            ],
            check=True,
        )

        if result.exists():
            selected.extend(pd.read_csv(result, sep=r"\s+").SNP.tolist())

    leads = candidates.loc[candidates.SNP.isin(selected)].sort_values(["CHR", "BP"]).copy()
    leads.insert(0, "trait", row.trait)
    leads.insert(
        0, "region_id", [f"{row.trait}__chr{int(c)}_{int(bp)}" for c, bp in zip(leads.CHR, leads.BP)]
    )

    leads["start"] = (leads.BP - WINDOW - 1).clip(lower=0).astype(int)
    leads["end"] = (leads.BP + WINDOW).astype(int)
    leads["window_bp"] = WINDOW
    leads["clump_r2"] = 0.1
    leads["clump_kb"] = 1000
    leads.to_csv(out / f"{row.trait}.csv", index=False, float_format="%.12e")

    print(row.trait, "independent lead SNPs", len(leads), "regions saved", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", type=int, choices=range(24))
    prepare(parser.parse_args().index)

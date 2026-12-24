#!/usr/bin/env python3

import os

_base = os.path.abspath(os.getenv("SKULL_PROJECT", "."))

from pathlib import Path
import argparse
import io
import subprocess
import zipfile
import numpy as np
import pandas as pd
from scipy.special import log_ndtr

ROOT = Path(_base + "/gwas/08_fuma_input")
COLOC = ROOT.parent / "10_colocalization"
OUT = ROOT / "03_results/novelty/full_gwas_comparison"
DATA = ROOT / "02_data/novelty_reference/full_gwas_scan"
TABIX = _base + "/software/bin/tabix"
THRESHOLD = -np.log10(5e-6)


def inputs():
    loci = pd.read_csv(ROOT / "03_results/novelty/all_trait_loci_novelty_screen.csv")
    manifest = pd.read_csv(COLOC / "02_data/metadata/analysis_traits.csv")
    return loci, manifest


def summarize(snps, loci, row, scope):

    records = []
    for chrom, group in loci.groupby("chr"):
        data = snps.loc[snps.CHR.eq(chrom)].sort_values("BP").reset_index(drop=True)
        bp = data.BP.to_numpy()
        for locus in group.itertuples(index=False):
            left, right = np.searchsorted(bp, [locus.start, locus.end], side="left")
            right = np.searchsorted(bp, locus.end, side="right")
            subset = data.iloc[left:right]
            best = subset.loc[subset.LOG10P.idxmax()] if len(subset) else None
            records.append(
                dict(
                    trait=locus.trait,
                    GenomicLocus=locus.GenomicLocus,
                    merged_region_id=locus.merged_region_id,
                    chr=chrom,
                    start=locus.start,
                    end=locus.end,
                    index_snp=locus.index_snp,
                    external_trait=row.trait,
                    external_label=row.label,
                    domain=row.domain,
                    scope=scope,
                    n_available_variants=len(subset),
                    n_p_lt_5e6=int((subset.LOG10P > THRESHOLD).sum()),
                    n_p_lt_5e8=int((subset.LOG10P > -np.log10(5e-8)).sum()),
                    top_snp=best.SNP if best is not None else "",
                    top_bp=best.BP if best is not None else np.nan,
                    top_log10p=best.LOG10P if best is not None else np.nan,
                )
            )
    return pd.DataFrame(records)


def normalized():

    loci, manifest = inputs()
    regions = pd.read_csv(ROOT / "03_results/novelty/merged_regions_novelty_screen.csv")
    queries = [f"{r.chr}:{r.start}-{r.end}" for r in regions.itertuples(index=False)]
    for row in manifest.loc[manifest.domain.ne("skull")].itertuples(index=False):
        target = OUT / "normalized_by_trait" / f"{row.trait}.csv"
        if target.exists():
            continue
        if not (COLOC / "02_data/metadata/parameters" / f"{row.trait}.csv").exists():
            continue
        text = subprocess.check_output([TABIX, row.normalized_path, *queries], text=True)
        snps = pd.read_csv(
            io.StringIO(text),
            sep="\t",
            header=None,
            names="CHR BP SNP A1 A2 BETA SE EAF N SOURCE_BP LOG10P".split(),
            usecols=["CHR", "BP", "SNP", "SOURCE_BP", "LOG10P"],
        )
        summary = summarize(snps, loci, row, "coloc_QC_1000G_common_variants")
        summary.to_csv(target, index=False, float_format="%.10e")
        print(
            row.trait,
            len(snps),
            "source_coordinate_differences",
            int((snps.BP != snps.SOURCE_BP).sum()),
            flush=True,
        )


def raw_dxa(index):

    loci, manifest = inputs()
    row = manifest.loc[manifest.domain.eq("dxa")].iloc[index]
    with zipfile.ZipFile(row.input_path) as archive:
        member = next(x for x in archive.namelist() if x.endswith(".txt"))

    awk = """NR==1{for(i=1;i<=NF;i++) k[$i]=i; print "CHR\\tBP\\tSNP\\tCHISQ";next}
    $(k["TEST"])=="ADD" && $(k["CHISQ"])>20.837 {print $(k["CHROM"])"\\t"$(k["GENPOS"])"\\t"$(k["ID"])"\\t"$(k["CHISQ"])}"""
    proc = subprocess.Popen(["unzip", "-p", row.input_path, member], stdout=subprocess.PIPE)
    text = subprocess.check_output(["awk", awk], stdin=proc.stdout, text=True)
    proc.stdout.close()
    proc.wait()
    snps = pd.read_csv(io.StringIO(text), sep="\t")
    snps["LOG10P"] = -(np.log(2) + log_ndtr(-np.sqrt(snps.CHISQ))) / np.log(10)
    snps = snps.loc[snps.LOG10P > THRESHOLD]

    ref = pd.read_pickle(COLOC / "02_data/reference/variant_reference.pkl")
    snps["SOURCE_BP"] = snps.BP
    snps["BP"] = snps.SNP.map(ref.BP).fillna(snps.BP).astype(int)
    snps.to_csv(DATA / f"{row.trait}_all_p_lt_5e6.csv.gz", index=False, float_format="%.10e")
    summarize(snps, loci, row, "raw_DXA_all_ADD_variants_p_lt_5e6").to_csv(
        OUT / "raw_dxa_by_trait" / f"{row.trait}.csv", index=False, float_format="%.10e"
    )
    print("Completed full source scan", row.trait, len(snps), "variants P<5e-6", flush=True)


def morris():

    loci, _ = inputs()
    path = ROOT / "02_data/novelty_reference/historical_bone/Morris2019_eBMD.txt.gz"
    awk = 'NR==1{print "CHR\\tBP\\tSNP\\tBETA\\tSE\\tP";next} $11<5e-6 {print $3"\\t"$4"\\t"$2"\\t"$9"\\t"$10"\\t"$11}'
    proc = subprocess.Popen(["gzip", "-dc", str(path)], stdout=subprocess.PIPE)
    text = subprocess.check_output(["awk", awk], stdin=proc.stdout, text=True)
    proc.stdout.close()
    proc.wait()
    snps = pd.read_csv(io.StringIO(text), sep="\t")
    snps["LOG10P"] = -(np.log(2) + log_ndtr(-np.abs(snps.BETA / snps.SE))) / np.log(10)
    positive = snps.P > 0
    snps.loc[positive, "LOG10P"] = -np.log10(snps.loc[positive, "P"])
    ref = pd.read_pickle(COLOC / "02_data/reference/variant_reference.pkl")
    snps["SOURCE_BP"] = snps.BP
    snps["BP"] = snps.SNP.map(ref.BP).fillna(snps.BP).astype(int)
    snps.to_csv(DATA / "Morris2019_eBMD_all_p_lt_5e6.csv.gz", index=False, float_format="%.10e")
    row = pd.Series(
        dict(trait="Morris2019_eBMD", label="Heel estimated BMD (N=426824)", domain="historical_bone")
    )
    summarize(snps, loci, row, "Morris2019_full_GWAS_source_P_lt_5e6").to_csv(
        OUT / "historical_by_study/Morris2019_eBMD.csv", index=False, float_format="%.10e"
    )
    print("Completed Morris2019", len(snps), "variants P<5e-6", flush=True)


def collect():

    loci, manifest = inputs()
    coverage = []
    for folder, domain in [
        ("normalized_by_trait", "all"),
        ("raw_dxa_by_trait", "dxa"),
        ("historical_by_study", "historical_bone"),
    ]:
        files = sorted((OUT / folder).glob("*.csv"))
        if not files:
            continue
        data = pd.concat([pd.read_csv(x) for x in files], ignore_index=True)
        data.to_csv(OUT / f"{folder}_all_locus_pairs.csv.gz", index=False, float_format="%.10e")
        for (t, d), g in data.groupby(["external_trait", "domain"]):
            coverage.append(
                dict(
                    scope=folder,
                    external_trait=t,
                    domain=d,
                    n_loci=len(g),
                    n_loci_p_lt_5e6=int(g.n_p_lt_5e6.gt(0).sum()),
                )
            )
        hits = data.loc[data.n_p_lt_5e6.gt(0)]
        hits.to_csv(OUT / f"{folder}_significant_pairs.csv", index=False, float_format="%.10e")
        counts = (
            hits.groupby(["trait", "GenomicLocus"])
            .agg(
                n_external_traits=("external_trait", "nunique"),
                external_traits=("external_trait", lambda x: ";".join(sorted(set(x)))),
                max_log10p=("top_log10p", "max"),
            )
            .reset_index()
        )
        loci = loci.merge(
            counts.rename(
                columns={c: f"{folder}_{c}" for c in ["n_external_traits", "external_traits", "max_log10p"]}
            ),
            on=["trait", "GenomicLocus"],
            how="left",
        )
    completed = len(list((OUT / "raw_dxa_by_trait").glob("*.csv")))
    loci["dxa_raw_sources_completed"] = completed
    loci["no_p_lt_5e6_in_all_50_dxa"] = completed == 50
    loci["no_p_lt_5e6_in_all_50_dxa"] &= loci.raw_dxa_by_trait_n_external_traits.fillna(0).eq(0)
    loci["candidate_after_50dxa_and_previous_screen"] = (
        loci.no_p_lt_5e6_in_all_50_dxa & loci.candidate_for_further_novelty_review
    )
    loci["candidate_after_available_historical_gwas"] = (
        loci.candidate_after_50dxa_and_previous_screen
        & loci.get("historical_by_study_n_external_traits", pd.Series(0, index=loci.index)).fillna(0).eq(0)
    )
    focal = pd.read_csv(
        ROOT / "02_data/novelty_reference/catalog_20261202/focal_brain_prior_associations.csv"
    )
    loci["focal_published_brain_signal_in_locus"] = [
        ";".join(sorted(set(focal.loc[focal.chr37.eq(r.chr) & focal.bp37.between(r.start, r.end), "rsID"])))
        for r in loci.itertuples(index=False)
    ]
    loci["confirmed_novel_global"] = False
    loci.to_csv(OUT / "all_loci_with_full_gwas_evidence.csv", index=False, float_format="%.10e")
    loci.loc[loci.candidate_after_50dxa_and_previous_screen].to_csv(
        OUT / "candidate_loci_relative_to_50dxa.csv", index=False, float_format="%.10e"
    )
    loci.loc[loci.candidate_after_available_historical_gwas].to_csv(
        OUT / "candidate_loci_after_available_historical_gwas.csv", index=False, float_format="%.10e"
    )
    pd.DataFrame(
        columns=["trait", "GenomicLocus", "rsID", "chr", "bp", "confirmed_novel", "scope", "evidence"]
    ).to_csv(OUT / "confirmed_novel_red_labels.csv", index=False)
    pd.DataFrame(coverage).to_csv(OUT / "completed_gwas_sources.csv", index=False)
    print(pd.DataFrame(coverage).groupby(["scope", "domain"]).size().to_string(), flush=True)
    for scope in ["normalized_by_trait", "raw_dxa_by_trait"]:
        for snp in ["rs59432884", "rs7561623", "rs12146713"]:
            print(
                scope,
                snp,
                loci.loc[
                    loci.index_snp.eq(snp),
                    [
                        "trait",
                        f"{scope}_n_external_traits",
                        f"{scope}_max_log10p",
                        "focal_published_brain_signal_in_locus",
                    ],
                ].to_string(index=False),
                flush=True,
            )
    print(
        "candidate trait-loci after 50DXA:",
        int(loci.candidate_after_50dxa_and_previous_screen.sum()),
        flush=True,
    )
    regions = loci.groupby("merged_region_id")[
        ["candidate_after_50dxa_and_previous_screen", "candidate_after_available_historical_gwas"]
    ].all()
    regions.to_csv(OUT / "merged_region_candidate_status.csv")
    print("Conservative merged candidates:", regions.sum().to_dict(), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--normalized", action="store_true")
    p.add_argument("--raw-dxa", type=int)
    p.add_argument("--morris", action="store_true")
    p.add_argument("--collect", action="store_true")
    a = p.parse_args()
    for folder in [OUT / "normalized_by_trait", OUT / "raw_dxa_by_trait", OUT / "historical_by_study", DATA]:
        folder.mkdir(parents=True, exist_ok=True)
    if a.normalized:
        normalized()
    elif a.raw_dxa is not None:
        raw_dxa(a.raw_dxa)
    elif a.morris:
        morris()
    elif a.collect:
        collect()

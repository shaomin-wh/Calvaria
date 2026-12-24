#!/usr/bin/env python3

import os

_base = os.path.abspath(os.getenv("SKULL_PROJECT", "."))

from pathlib import Path
import pandas as pd
from scipy.stats import false_discovery_control

ROOT = Path(_base + "/gwas/08_fuma_input")
OUT = ROOT / "03_results/fuma_tables"
OUT.mkdir(parents=True, exist_ok=True)
mapping = pd.read_csv(ROOT / "02_data/fuma_results/fuma_job_trait_mapping.csv")
names = {
    "leadSNPs.txt": "all_lead_snps.csv",
    "GenomicRiskLoci.txt": "all_genomic_risk_loci.csv",
    "IndSigSNPs.txt": "all_independent_significant_snps.csv",
    "genes.txt": "all_mapped_genes.csv",
    "gwascatalog.txt": "all_gwascatalog.csv.gz",
    "xqtls.txt": "all_xqtls.csv.gz",
    "magma.genes.out": "all_magma_genes.csv.gz",
    "snps.txt": "all_candidate_snps.csv.gz",
}
gsa_names = {
    "magma.gsa.out": "all_magma_gene_sets.csv.gz",
    "magma_exp_gtex_v8_ts_avg_log2TPM.gsa.out": "all_magma_gtex_v8_54_tissues.csv",
    "magma_exp_gtex_v8_ts_general_avg_log2TPM.gsa.out": "all_magma_gtex_v8_30_tissues.csv",
}
names.update(gsa_names)
tables = {k: [] for k in names}


def joined(series):
    return ";".join(sorted(set(str(v) for v in series.dropna() if str(v) not in ["NA", "nan", ""])))


for row in mapping.itertuples(index=False):
    folder = ROOT / "02_data/fuma_results/extracted" / Path(row.extracted_path).name
    d = {
        name: pd.read_csv(folder / name, sep=r"\s+" if name.startswith("magma") else "\t", comment="#")
        for name in names
    }
    lead, loci, genes, catalog, xqtl, magma, snps = (
        d[n]
        for n in [
            "leadSNPs.txt",
            "GenomicRiskLoci.txt",
            "genes.txt",
            "gwascatalog.txt",
            "xqtls.txt",
            "magma.genes.out",
            "snps.txt",
        ]
    )

    annotation = snps.drop_duplicates("uniqID").set_index("uniqID")
    lead["nearest_gene"] = lead.uniqID.map(annotation.nearestGene)
    lead["nearest_gene_distance"] = lead.uniqID.map(annotation.dist)
    lead["functional_annotation"] = lead.uniqID.map(annotation.func)
    lead["CADD"] = lead.uniqID.map(annotation.CADD)
    g = genes.assign(locus_id=genes.GenomicLocus.astype(str).str.split(";")).explode("locus_id")
    x = xqtl.assign(locus_id=xqtl.genomicriskloci.astype(str).str.split(";")).explode("locus_id")
    posgenes = g.groupby("locus_id").symbol.agg(joined)
    xgenes = x.groupby("locus_id").protein.agg(joined)
    for frame in [lead, loci]:
        frame["locus_id"] = frame.GenomicLocus.astype(str)
        frame["bp"] = frame.pos
        frame["locus_positional_genes"] = frame.locus_id.map(posgenes).fillna("")
        frame["locus_xqtl_genes"] = frame.locus_id.map(xgenes).fillna("")
        frame["output_build"] = "GRCh37"

    magma["bonferroni_p"] = (magma.P * len(magma)).clip(upper=1)
    magma["bonferroni_significant"] = magma.bonferroni_p.lt(0.05)
    for name in gsa_names:
        gs = d[name]
        gs["bonferroni_p"] = (gs.P * len(gs)).clip(upper=1)
        gs["fdr_p"] = false_discovery_control(gs.P)
    for name, frame in d.items():
        frame.insert(0, "job_id", row.job_id)
        frame.insert(0, "trait", row.trait)
        tables[name].append(frame)

for name, frames in tables.items():
    pd.concat(frames, ignore_index=True).to_csv(OUT / names[name], index=False, float_format="%.12e")

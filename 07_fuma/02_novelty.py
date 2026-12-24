#!/usr/bin/env python3

import os

_base = os.path.abspath(os.getenv("SKULL_PROJECT", "."))

from pathlib import Path
import argparse
import re
import zipfile
import xml.etree.ElementTree as ET
import pandas as pd
import numpy as np

ROOT = Path(_base + "/gwas/08_fuma_input")
REF = ROOT / "02_data/novelty_reference"
OUT = ROOT / "03_results/novelty"


def reference(
    filename="Zhao2026_SupplementaryData.xlsx",
    prefix="Zhao2026",
    sheets=["Index", "Data S8", "Data S9", "Data S10", "Data S11"],
):

    with zipfile.ZipFile(REF / filename) as z:
        ns = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
        strings = ["".join(e.itertext()) for e in ET.fromstring(z.read("xl/sharedStrings.xml"))]
        wb = ET.fromstring(z.read("xl/workbook.xml"))
        rels = {
            e.attrib["Id"]: e.attrib["Target"] for e in ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
        }
        for sheet in wb.find("s:sheets", ns):
            name = sheet.attrib["name"]
            if name not in sheets:
                continue
            rid = sheet.attrib["{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"]
            rows = []
            for row in ET.fromstring(z.read("xl/" + rels[rid])).findall("s:sheetData/s:row", ns):
                cells = {}
                for c in row:
                    col = re.sub("[0-9]", "", c.attrib["r"])
                    value = c.find("s:v", ns)
                    value = "" if value is None else value.text
                    cells[col] = strings[int(value)] if c.attrib.get("t") == "s" else value
                rows.append(cells)
            frame = pd.DataFrame(rows)
            frame.to_csv(REF / f"{prefix}_{name.replace(' ', '_')}_raw.csv", index=False)
            print(name, len(frame), frame.head(5).to_string(index=False), flush=True)


def raw_table(name, header=0):
    d = pd.read_csv(REF / name, dtype=str).fillna("")
    d.columns = d.iloc[header].tolist()
    return d.iloc[header + 1 :].reset_index(drop=True)


def joined(values):
    return ";".join(sorted(set(str(x) for x in values if pd.notna(x) and str(x) not in ["", "nan", "NA"])))


def main():

    tables = ROOT / "03_results/fuma_tables"
    loci = pd.read_csv(tables / "all_genomic_risk_loci.csv")
    catalog = pd.read_csv(tables / "all_gwascatalog.csv.gz", low_memory=False)
    genes = pd.read_csv(tables / "all_mapped_genes.csv")
    zhao = raw_table("Zhao2026_Data_S9_raw.csv").rename(
        columns={"CHR": "chr", "Start": "start", "End": "end", "RsID": "rsID"}
    )
    for c in ["chr", "start", "end"]:
        zhao[c] = pd.to_numeric(zhao[c])
    zhao.to_csv(OUT / "reference_zhao2026_loci.csv", index=False)

    ref = pd.read_pickle(ROOT.parent / "10_colocalization/02_data/reference/variant_reference.pkl")
    extra = pd.read_csv(REF / "extra_reference_rsids_GRCh37.csv").set_index("rsID")
    cranial23 = pd.read_csv(REF / "Cranial2023_leads.csv")
    cranial25 = raw_table("Cranial2025_Supp._Data_1_raw.csv", header=1)
    cranial25["cFDR"] = pd.to_numeric(cranial25.cFDR)
    skullbmd23 = pd.read_csv(REF / "SkullBMD2023_leads.csv")
    bone_prior = raw_table("SkullBMD2023_Supplementary_Data_4_raw.csv", header=1).rename(
        columns={"Rsid": "rsID", "CHR": "chr37", "BP": "bp37"}
    )
    bone_prior = bone_prior.loc[bone_prior.rsID.str.startswith("rs")].copy()
    for col in ["chr37", "bp37"]:
        bone_prior[col] = pd.to_numeric(bone_prior[col])
    skullbmd23.to_csv(OUT / "reference_skullbmd2023_leads.csv", index=False)
    bone_prior.to_csv(OUT / "reference_previous_bone_leads.csv", index=False)
    for data, year in [(cranial23, 2023), (cranial25, 2025)]:
        data["chr37"] = data.rsID.map(ref.REF_CHR).fillna(data.rsID.map(extra.chr37))
        data["bp37"] = data.rsID.map(ref.BP).fillna(data.rsID.map(extra.bp37))
        data.to_csv(OUT / f"reference_cranial{year}_leads.csv", index=False)
    print(
        "Cranial reference mapped:",
        len(cranial23),
        cranial23.bp37.notna().sum(),
        len(cranial25),
        cranial25.bp37.notna().sum(),
        flush=True,
    )

    traittext = catalog.Trait.fillna("").str.lower()
    catalog["bone_mineral"] = traittext.str.contains(
        r"bone.*(?:mineral|density|mass|size|area)|mineral.*(?:density|content)|osteoporosis|\bbmd\b|\bbmc\b",
        regex=True,
    )
    catalog["cranial"] = traittext.str.contains(
        r"cranial|cranium|skull|calvari|craniosynost|head circumference|head size|cephalic|neurocran|vault",
        regex=True,
    )
    catalog["facial_other"] = (
        traittext.str.contains(
            r"facial|face shape|face morphology|forehead|mandib|jaw|chin morphology", regex=True
        )
        & ~catalog.cranial
    )
    catalog["bone_or_cranial"] = catalog.bone_mineral | catalog.cranial
    catalog.to_csv(OUT / "catalog_records_classified.csv.gz", index=False)
    groups = {(t, int(l)): g for (t, l), g in catalog.groupby(["trait", "GenomicLocus"])}

    records = []
    for row in loci.itertuples(index=False):
        match = zhao.loc[zhao.chr.eq(row.chr) & zhao.start.le(row.end) & zhao.end.ge(row.start)]
        d = dict(
            trait=row.trait,
            GenomicLocus=row.GenomicLocus,
            chr=row.chr,
            start=row.start,
            end=row.end,
            index_snp=row.rsID,
            index_pos=row.pos,
            p=row.p,
            overlaps_zhao2026=bool(len(match)),
            zhao_index_snps=joined(match.rsID),
            zhao_bone_traits=joined(match["Bone Measure"]),
        )
        for prefix, prior in [
            ("cranial2023", cranial23),
            ("cranial2025", cranial25),
            ("skullbmd2023", skullbmd23),
            ("previous_bone", bone_prior),
        ]:
            previous = prior.loc[prior.chr37.eq(row.chr) & prior.bp37.notna()].copy()
            previous["distance_to_locus_bp"] = np.maximum(
                0, np.maximum(row.start - previous.bp37, previous.bp37 - row.end)
            )
            near = previous.loc[previous.distance_to_locus_bp.le(500000)]
            d[f"{prefix}_lead_within_locus"] = bool(previous.distance_to_locus_bp.eq(0).any())
            d[f"{prefix}_lead_within_500kb"] = bool(len(near))
            d[f"{prefix}_near_lead_snps"] = joined(near.rsID)
            d[f"{prefix}_nearest_lead_distance_bp"] = previous.distance_to_locus_bp.min()
        c = groups.get((row.trait, int(row.GenomicLocus)), catalog.iloc[:0])
        d["catalog_any_record"] = bool(len(c))
        for category in ["bone_mineral", "cranial", "facial_other"]:
            matched = c.loc[c[category]]
            d[f"catalog_{category}"] = bool(len(matched))
            d[f"catalog_{category}_traits"] = joined(matched.Trait)
            d[f"catalog_{category}_pmids"] = joined(matched.PMID)
        d["catalog_all_traits"] = joined(c.Trait)
        d["catalog_publication_latest"] = c.Date.max() if len(c) else ""
        d["catalog_addition_latest"] = c.DateAddedToCatalog.max() if len(c) else ""
        prior_cranial = (
            d["catalog_cranial"]
            or d["cranial2023_lead_within_500kb"]
            or d["cranial2025_lead_within_500kb"]
            or d["skullbmd2023_lead_within_500kb"]
        )
        prior_bone = (
            d["catalog_bone_mineral"] or d["overlaps_zhao2026"] or d["previous_bone_lead_within_500kb"]
        )
        d["evidence_category"] = (
            "near_or_at_reported_cranial_signal"
            if prior_cranial
            else "reported_bone_mineral_region"
            if prior_bone
            else "candidate_other_traits_reported"
            if d["catalog_any_record"]
            else "candidate_no_hit_in_screened_sources"
        )
        d["candidate_for_further_novelty_review"] = not (prior_cranial or prior_bone)
        d["strict_novelty_established"] = False
        records.append(d)
    result = pd.DataFrame(records).sort_values(["chr", "start", "end"])

    union, chromosome, right = 0, None, -1
    for i, row in result.iterrows():
        if row.chr != chromosome or row.start > right:
            union += 1
            chromosome = row.chr
            right = row.end
        else:
            right = max(right, row.end)
        result.loc[i, "merged_region_id"] = f"region_{union:04d}"
    merged = []
    for key, group in result.groupby("merged_region_id", sort=False):
        candidate = bool(group.candidate_for_further_novelty_review.all())
        merged.append(
            dict(
                merged_region_id=key,
                chr=group.chr.iloc[0],
                start=group.start.min(),
                end=group.end.max(),
                n_trait_loci=len(group),
                n_traits=group.trait.nunique(),
                traits=joined(group.trait),
                index_snps=joined(group.index_snp),
                min_p=group.p.min(),
                evidence_categories=joined(group.evidence_category),
                candidate_for_further_novelty_review=candidate,
                strict_novelty_established=False,
            )
        )
    merged = pd.DataFrame(merged)
    result.to_csv(OUT / "all_trait_loci_novelty_screen.csv", index=False, float_format="%.10e")
    merged.to_csv(OUT / "merged_regions_novelty_screen.csv", index=False, float_format="%.10e")

    genes["GenomicLocus"] = genes.GenomicLocus.astype(str).str.split(";")
    genes = genes.explode("GenomicLocus")
    genes["GenomicLocus"] = pd.to_numeric(genes.GenomicLocus)
    g = genes.merge(
        result[
            [
                "trait",
                "GenomicLocus",
                "merged_region_id",
                "evidence_category",
                "candidate_for_further_novelty_review",
            ]
        ],
        on=["trait", "GenomicLocus"],
        how="left",
    )
    known23 = set(re.findall(r"\b[A-Z][A-Z0-9-]+\b", " ".join(cranial23.reported_genes)))
    known25 = set(
        re.findall(
            r"\b[A-Z][A-Z0-9-]+\b",
            " ".join(cranial25["Genes (GREAT)"]) + " " + " ".join(cranial25["Genes (Manual)"]),
        )
    )
    g["reported_in_cranial2023_gene_annotations"] = g.symbol.isin(known23)
    g["reported_in_cranial2025_gene_annotations"] = g.symbol.isin(known25)
    knownskullbmd = set(re.findall(r"\b[A-Z][A-Z0-9-]+\b", " ".join(skullbmd23.reported_genes)))
    g["reported_in_skullbmd2023_gene_annotations"] = g.symbol.isin(knownskullbmd)
    g["strict_new_gene_established"] = False
    g.to_csv(OUT / "all_mapped_genes_novelty_context.csv", index=False, float_format="%.10e")
    candidates = result.loc[result.candidate_for_further_novelty_review].copy()
    gsum = g.groupby(["trait", "GenomicLocus"]).symbol.agg(joined)
    candidates = candidates.merge(
        gsum.rename("positional_candidate_genes"), on=["trait", "GenomicLocus"], how="left"
    )
    candidates.sort_values("p").to_csv(
        OUT / "candidate_trait_loci_for_review.csv", index=False, float_format="%.10e"
    )
    counts = (
        result.groupby("evidence_category")
        .agg(
            n_trait_loci=("trait", "size"),
            n_traits=("trait", "nunique"),
            n_merged_regions=("merged_region_id", "nunique"),
        )
        .reset_index()
    )
    counts.to_csv(OUT / "novelty_evidence_counts.csv", index=False)
    print(counts.to_string(index=False), flush=True)
    print(
        "Merged regions",
        len(merged),
        "candidate regions",
        merged.candidate_for_further_novelty_review.sum(),
        flush=True,
    )
    print(
        candidates[["trait", "index_snp", "p", "positional_candidate_genes", "evidence_category"]]
        .sort_values("p")
        .head(20)
        .to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.reference:
        reference()
        reference("Cranial2025_SupplementaryData.xlsx", "Cranial2025", ["Supp. Data 1"])
        reference("SkullBMD2023_Data4.xlsx", "SkullBMD2023", ["Supplementary Data 4"])
    else:
        main()

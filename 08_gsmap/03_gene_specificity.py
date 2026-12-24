import os

_base = os.path.abspath(os.getenv("SKULL_PROJECT", "."))

from pathlib import Path
import json
import numpy as np
import pandas as pd
import anndata as ad

ROOT = Path(_base)
BASE = ROOT / "gwas/07_gsmap"
FUMA = ROOT / "gwas/08_fuma_input/03_results/fuma_tables"
OUT = BASE / "03_results/04_gene_specificity"
OUT.mkdir(parents=True, exist_ok=True)
ATLASES = ["human_9PCW_calvaria", "mouse_E16_5_MOSTA"]

fuma = pd.read_csv(FUMA / "all_mapped_genes.csv")
fuma = fuma[["trait", "symbol"]].rename(columns={"symbol": "gene"}).drop_duplicates()
fuma["FUMA_positional_mapping"] = True
magma = pd.read_csv(FUMA / "all_magma_genes.csv.gz").query("bonferroni_p < 0.05")
magma = magma[["trait", "SYMBOL", "bonferroni_p"]].rename(
    columns={"SYMBOL": "gene", "bonferroni_p": "MAGMA_P_Bonferroni"}
)
evidence = fuma.merge(magma, on=["trait", "gene"], how="outer").dropna(subset=["gene"])
candidate_genes = sorted(set(evidence.gene))
ann_tests = pd.read_csv(BASE / "03_results/02_main_tables/02_all_atlas_trait_associations.csv")
profiles, associations, inventories = [], [], []

for atlas in ATLASES:
    print("Reading", atlas, flush=True)
    source = BASE / "03_results/03_detailed" / atlas
    latent = source / "latent_to_gene"
    meta = json.loads((latent / "marker_scores.meta.json").read_text())
    data = ad.read_h5ad(latent / "concatenated_latent_adata.h5ad", backed="r")
    genes = [g for g in candidate_genes if g in data.var_names]
    positions = data.var_names.get_indexer(genes)

    order = np.fromfile(latent / meta["row_layout"]["mapping_file"], dtype="int64")
    obs = data.obs.iloc[order].copy()
    raw = np.memmap(latent / "marker_scores.dat", mode="r", dtype=meta["dtype"], shape=tuple(meta["shape"]))
    scores = np.empty((len(obs), len(genes)), dtype="float32")
    for start in range(0, len(obs), 1024):
        scores[start : start + 1024] = raw[start : start + 1024][:, positions]
    data.file.close()
    labels = obs["annotation"].astype(str).to_numpy()

    rows = []
    for label in sorted(set(labels)):
        x = scores[labels == label]
        rows.append(
            pd.DataFrame(
                {
                    "atlas_id": atlas,
                    "annotation": label,
                    "gene": genes,
                    "n_spots": len(x),
                    "full_median_GSS": np.median(x, axis=0),
                    "full_mean_GSS": x.mean(axis=0),
                    "positive_GSS_fraction": (x > 0).mean(axis=0),
                }
            )
        )
    profile = pd.concat(rows, ignore_index=True)
    profile["annotation_rank_within_gene"] = profile.groupby("gene").full_median_GSS.rank(
        method="min", ascending=False
    )
    profiles.append(profile)

    peaks = profile[profile.annotation_rank_within_gene == 1].copy()
    zeros = peaks[peaks.full_median_GSS == 0].drop_duplicates("gene").copy()
    zeros["annotation"] = np.nan
    peaks = pd.concat([peaks[peaks.full_median_GSS > 0], zeros])
    peaks = peaks[["gene", "annotation", "full_median_GSS"]].rename(
        columns={"annotation": "full_peak_annotation"}
    )

    spatial = pd.read_parquet(source / "report_data/spot_metadata.parquet").set_index("spot")
    traits = sorted(set(evidence.trait))
    signals = spatial.loc[obs.index, traits].to_numpy(dtype="float64")
    signals -= signals.mean(axis=0)
    scores -= scores.mean(axis=0)
    denominator = np.sqrt(np.einsum("ij,ij->j", scores, scores, dtype="float64"))[:, None]
    denominator = denominator * np.sqrt(np.einsum("ij,ij->j", signals, signals))[None, :]
    numerator = scores.T @ signals
    pcc = np.divide(numerator, denominator, out=np.full_like(numerator, np.nan), where=denominator > 0)
    full = pd.DataFrame(pcc, index=genes, columns=traits).rename_axis("gene").reset_index()
    full = full.melt(id_vars="gene", var_name="trait", value_name="full_spatial_PCC")
    full = full.merge(evidence, on=["trait", "gene"])
    full["PCC_rank_among_genetic_candidates"] = full.groupby("trait").full_spatial_PCC.rank(
        method="min", ascending=False
    )
    full = full.merge(peaks, on="gene")

    reports = []
    for path in sorted((source / "report_data/gss_stats").glob("gene_trait_correlation_*.csv")):
        r = pd.read_csv(path)
        r["report_rank_among_expressed_genes"] = r.PCC.rank(method="min", ascending=False)
        reports.append(r)
    report = pd.concat(reports).rename(
        columns={
            "PCC": "report_PCC",
            "Annotation": "report_peak_annotation",
            "Median_GSS": "report_median_GSS",
        }
    )
    full = full.merge(report, on=["trait", "gene"], how="left")
    full["atlas_id"] = atlas
    full["n_full_spots"] = len(obs)
    full = full.merge(
        ann_tests[["atlas_id", "trait", "annotation", "p_fdr_within_trait"]],
        left_on=["atlas_id", "trait", "full_peak_annotation"],
        right_on=["atlas_id", "trait", "annotation"],
        how="left",
    )
    full = full.rename(columns={"p_fdr_within_trait": "peak_annotation_P_FDR"})
    associations.append(full)
    inventories.append(
        {
            "atlas_id": atlas,
            "full_spots": len(obs),
            "atlas_genes": raw.shape[1],
            "genetic_candidate_genes_present": len(genes),
        }
    )
    print("Finished", atlas, len(genes), "candidate genes", flush=True)

pd.concat(profiles).to_csv(OUT / "01_candidate_GSS_by_annotation.csv", index=False, float_format="%.9e")
combined = pd.concat(associations, ignore_index=True)
combined.to_csv(OUT / "02_GSS_genetic_evidence_by_trait.csv", index=False, float_format="%.9e")
selected = combined[
    (combined.MAGMA_P_Bonferroni < 0.05)
    & (combined.peak_annotation_P_FDR < 0.05)
    & (combined.full_spatial_PCC > 0)
]
selected.sort_values(["atlas_id", "trait", "full_spatial_PCC"], ascending=[True, True, False]).to_csv(
    OUT / "03_MAGMA_supported_spatial_candidates.csv", index=False, float_format="%.9e"
)
pd.DataFrame(inventories).to_csv(OUT / "04_atlas_summary.csv", index=False)

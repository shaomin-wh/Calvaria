import os

_base = os.path.abspath(os.getenv("SKULL_PROJECT", "."))

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control

ROOT = Path(_base + "/gwas/07_gsmap")
DATA = ROOT / "02_data"
OUT = ROOT / "03_results/02_main_tables"
OUT.mkdir(parents=True, exist_ok=True)
atlases = pd.read_csv(DATA / "analysis_atlases.tsv", sep="\t")
annotations = pd.read_csv(DATA / "analysis_annotations.tsv", sep="\t", dtype={"annotation": str})
traits = pd.read_csv(DATA / "analysis_traits.tsv", sep="\t")

rows = []
for atlas in atlases.itertuples():
    folder = ROOT / "03_results/03_detailed" / atlas.atlas_id
    for path in sorted((folder / "cauchy_combination").glob("*.cauchy.csv")):
        frame = pd.read_csv(path, dtype={"annotation": str})
        frame["atlas_id"] = atlas.atlas_id
        frame["source_file"] = str(path)
        rows.append(frame)

result = annotations.merge(traits, how="cross")
observed = (
    pd.concat(rows, ignore_index=True)
    if rows
    else pd.DataFrame(
        columns=["atlas_id", "trait", "annotation_name", "annotation", "p_cauchy", "total_spots"]
    )
)
result = result.merge(observed, on=["atlas_id", "trait", "annotation_name", "annotation"], how="left")
result = result.merge(atlases.drop(columns=["annotation"]), on="atlas_id", how="left")
result["status"] = np.where(result.p_cauchy.notna(), "completed", "not_available")
result.loc[result.total_spots.eq(0), "status"] = "no_valid_spots"
result.loc[result.total_spots.eq(0), "p_cauchy"] = np.nan
result["p_at_numerical_floor"] = result.p_cauchy.le(1e-300)
result.loc[result.p_cauchy.eq(0), "p_cauchy"] = 1e-300
result["neg_log10_p_cauchy"] = -np.log10(result.p_cauchy)

for keys, suffix in [(["trait"], "within_trait"), (["atlas_id", "trait"], "within_atlas_trait")]:
    for _, group in result.groupby(keys, sort=False):
        p = group.p_cauchy.fillna(1).to_numpy()
        present = group.p_cauchy.notna().to_numpy()
        result.loc[group.index, f"n_tests_{suffix}"] = len(p)
        result.loc[group.index, f"p_bonferroni_{suffix}"] = np.where(
            present, np.minimum(p * len(p), 1), np.nan
        )
        result.loc[group.index, f"p_fdr_{suffix}"] = np.where(present, false_discovery_control(p), np.nan)

result = result.sort_values(["index", "atlas_id", "p_cauchy"])
result.to_csv(OUT / "02_all_atlas_trait_associations.csv", index=False, float_format="%.10e")
result.loc[result.p_fdr_within_trait < 0.05].to_csv(
    OUT / "03_significant_associations_fdr.csv", index=False, float_format="%.10e"
)

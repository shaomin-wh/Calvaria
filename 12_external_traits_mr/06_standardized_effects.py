import os

_base = os.path.abspath(os.getenv("SKULL_PROJECT", "."))
from pathlib import Path
import pandas as pd
import numpy as np

gwas = Path(_base + "/gwas")
out = gwas / "12_disease_expansion/03_results/02_main_tables"
sd = pd.read_csv(gwas / "03_results/03_tables/phenotype_summary.csv").set_index("trait")
m = (
    pd.read_csv(out / "all_bidirectional_MR.csv", dtype={"p": str, "p_bonferroni": str})
    .query("domain == 'disease'")
    .copy()
)
m["skull_trait_SD"] = m.skull_trait.map(sd["std"])
forward = m.direction.eq("skull_to_external")
factor = np.where(forward, m.skull_trait_SD, 1 / m.skull_trait_SD)
m["z_statistic"] = m.b / m.se
m["effect_scale"] = np.where(
    forward,
    "Disease OR per 1 SD higher skull phenotype",
    "Skull phenotype SD per 1-unit higher log-odds of disease",
)
for old, new in [
    ("b", "beta_scaled"),
    ("se", "se_scaled"),
    ("ci_lower", "ci_lower_scaled"),
    ("ci_upper", "ci_upper_scaled"),
]:
    m[new] = m[old] * factor
for old, new in [
    ("beta_scaled", "OR_per_skull_SD"),
    ("ci_lower_scaled", "OR_per_skull_SD_ci_lower"),
    ("ci_upper_scaled", "OR_per_skull_SD_ci_upper"),
]:
    m[new] = np.nan
    m.loc[forward, new] = np.exp(m.loc[forward, old])
m.to_csv(out / "disease_mr_scaled.csv", index=False)

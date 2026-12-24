import os

_base = os.path.abspath(os.getenv("SKULL_PROJECT", "."))

from pathlib import Path

import argparse

PROJECT = Path(_base)
SKULL_FILE = PROJECT / "02_data/20_analysis_dataset/skull_analysis_with_covariates.parquet"
ORGAN_FILE = Path(_base + "/inputs/organ_age_gaps.csv")
OUTPUT = PROJECT / "03_results/14_proteomic_organ_age"
REGIONS = ["frontal", "occipital", "left_parietal", "right_parietal"]
METRICS = [
    "thickness_mean_mm",
    "thickness_sd_mm",
    "outer_area_cm2",
    "volume_ml",
    "curvature_outer_core3mm_mean_per_mm",
    "curvature_outer_core3mm_sd_per_mm",
]
TRAITS = [f"{region}_{metric}" for region in REGIONS for metric in METRICS]
ORGANS = [
    "Adipose",
    "Artery",
    "Brain",
    "Heart",
    "Immune",
    "Intestine",
    "Kidney",
    "Liver",
    "Lung",
    "Muscle",
    "Pancreas",
]

ORGAN_COLUMNS = dict(zip(ORGANS, ORGANS))
NUMERIC = ["age", "townsend", "bmi", "sleep_duration", "physical_activity", "height_cm", "icv"]
CATEGORICAL = ["gender", "ethnicity", "smoking_status", "drinking_status", "edu_level", "imaging_centre"]
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd
from scipy.linalg import qr
from scipy.stats import t as student_t


def scientific_p(logp):

    exponent = int(np.floor(logp / np.log(10)))
    return f"{np.exp(logp - exponent * np.log(10)):.9f}e{exponent:+d}"


def partial_correlation(values, trait, organ):

    data = values[[trait, organ] + NUMERIC + CATEGORICAL].dropna()
    n = len(data)
    numeric = data[NUMERIC].astype(float)
    numeric = (numeric - numeric.mean()) / numeric.std(ddof=1)
    categories = pd.get_dummies(data[CATEGORICAL].astype("category"), drop_first=True, dtype=float)
    cov = np.column_stack([np.ones(n), numeric.to_numpy(), categories.to_numpy()])
    q, triangular, _ = qr(cov, mode="economic", pivoting=True)
    rank = int(
        np.sum(abs(np.diag(triangular)) > np.finfo(float).eps * max(cov.shape) * abs(triangular[0, 0]))
    )
    q = q[:, :rank]
    xy = data[[trait, organ]].to_numpy(float)
    residual = xy - q @ (q.T @ xy)
    r = float(np.dot(residual[:, 0], residual[:, 1]) / np.sqrt(np.sum(residual**2, axis=0).prod()))
    df = n - rank - 1
    statistic = r * np.sqrt(df / (1 - r * r))
    logp = np.log(2) + student_t.logsf(abs(statistic), df)

    if not np.isfinite(logp):
        import mpmath as mp

        with mp.workdps(60):
            x = mp.mpf(df) / (df + mp.mpf(statistic) ** 2)
            logp = float(mp.log(mp.betainc(mp.mpf(df) / 2, mp.mpf(".5"), 0, x, regularized=True)))
    logbonf = min(0.0, logp + np.log(11))
    low, high = np.tanh(np.arctanh(r) + np.array([-1, 1]) * 1.959963984540054 / np.sqrt(n - rank - 2))
    return dict(
        n=n,
        r=r,
        ci_low=low,
        ci_high=high,
        t=statistic,
        df=df,
        p=scientific_p(logp),
        p_bonferroni=scientific_p(logbonf),
        significant_bonferroni=logbonf < np.log(0.05),
        covariate_rank=rank,
        n_tests_in_family=11,
        log_p=logp,
        log_p_bonferroni=logbonf,
    )


def main(skull_file=SKULL_FILE, organ_file=ORGAN_FILE, output=OUTPUT):
    tables = output / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    skull = pd.read_parquet(skull_file).set_index("eid")
    skull.index = skull.index.astype(str)
    organs = pd.read_csv(organ_file, dtype={"eid": str}).set_index("eid")
    organ_values = organs[list(ORGAN_COLUMNS.values())].rename(
        columns={v: k for k, v in ORGAN_COLUMNS.items()}
    )
    values = (
        skull[TRAITS + NUMERIC + CATEGORICAL]
        .join(organ_values, how="inner")
        .replace([np.inf, -np.inf], np.nan)
    )
    rows = []
    for region in REGIONS:
        for metric in METRICS:
            trait = f"{region}_{metric}"
            for organ in ORGANS:
                result = partial_correlation(values, trait, organ)
                rows.append(dict(trait=trait, region=region, metric=metric, organ=organ, **result))
            print(f"{trait}: 完成11项器官年龄差偏相关", flush=True)
    results = pd.DataFrame(rows)
    results.to_csv(tables / "organ_age_partial_correlations.csv", index=False, float_format="%.12g")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skull-file", type=Path, default=SKULL_FILE)
    parser.add_argument("--organ-file", type=Path, default=ORGAN_FILE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    main(args.skull_file, args.organ_file, args.output)

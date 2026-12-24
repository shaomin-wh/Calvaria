import os

_base = os.path.abspath(os.getenv("SKULL_PROJECT", "."))

from pathlib import Path

PROJECT = Path(_base)
DATA = PROJECT / "02_data/24_protein_associations"
OUTPUT = PROJECT / "03_results/10_protein_associations"
REGIONS = ["frontal", "occipital", "left_parietal", "right_parietal"]
METRICS = [
    "thickness_mean_mm",
    "thickness_sd_mm",
    "outer_area_cm2",
    "volume_ml",
    "curvature_outer_core3mm_mean_per_mm",
    "curvature_outer_core3mm_sd_per_mm",
]
TRAITS = [f"{region}_{metric}" for metric in METRICS for region in REGIONS]
NUMERIC = ["age", "townsend", "bmi", "sleep_duration", "physical_activity", "height_cm", "icv"]
CATEGORICAL = ["gender", "ethnicity", "smoking_status", "drinking_status", "edu_level", "imaging_centre"]
N_PROTEINS = 2920
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd
from scipy.linalg import qr
from scipy.special import log_ndtr


def scientific_p(logp):

    exponent = int(np.floor(logp / np.log(10)))
    return f"{np.exp(logp - exponent * np.log(10)):.8f}e{exponent:+d}"


def main():
    tables = OUTPUT / "02_main_tables"

    tables.mkdir(parents=True, exist_ok=True)
    values = pd.read_parquet(DATA / "protein2920_model_values.parquet")
    base = pd.read_parquet(DATA / "skull24_model_cohort.parquet").loc[values.index]
    fields, n = values.columns.tolist(), len(values)
    x_raw, y_raw = base[TRAITS].to_numpy(float), values.to_numpy(float)
    xm, xs = x_raw.mean(0), x_raw.std(0, ddof=1)
    ym, ys = y_raw.mean(0), y_raw.std(0, ddof=1)
    x, y = (x_raw - xm) / xs, (y_raw - ym) / ys
    numeric = base[NUMERIC].astype(float)
    numeric = (numeric - numeric.mean()) / numeric.std(ddof=1)
    categories = pd.get_dummies(base[CATEGORICAL].astype("category"), drop_first=True, dtype=float)
    cov = np.column_stack([np.ones(n), numeric.to_numpy(), categories.to_numpy()])
    q, triangular, _ = qr(cov, mode="economic", pivoting=True)
    rank = int(
        np.sum(abs(np.diag(triangular)) > np.finfo(float).eps * max(cov.shape) * abs(triangular[0, 0]))
    )
    q = q[:, :rank]
    rx, ry = x - q @ (q.T @ x), y - q @ (q.T @ y)
    xx = np.sum(rx * rx, axis=0)
    beta = (rx.T @ ry) / xx[:, None]
    cov_leverage = np.sum(q * q, axis=1)
    rows = []
    for j, trait in enumerate(TRAITS):
        leverage = cov_leverage + rx[:, j] ** 2 / xx[j]
        weight = rx[:, j] / xx[j] / (1 - leverage)
        se = np.empty(N_PROTEINS)
        for start in range(0, N_PROTEINS, 128):
            stop = min(start + 128, N_PROTEINS)
            residual = ry[:, start:stop] - rx[:, j, None] * beta[j, start:stop]
            se[start:stop] = np.sqrt(np.sum((residual * weight[:, None]) ** 2, axis=0))
        logp = np.log(2) + log_ndtr(-np.abs(beta[j] / se))
        logbonf = np.minimum(0, logp + np.log(N_PROTEINS))
        order = np.argsort(logp)
        logq = np.empty(N_PROTEINS)
        adjusted = logp[order] + np.log(N_PROTEINS / np.arange(1, N_PROTEINS + 1))
        logq[order] = np.minimum(0, np.minimum.accumulate(adjusted[::-1])[::-1])
        result = pd.DataFrame(
            dict(
                exposure=trait,
                region=REGIONS[j % 4],
                metric=METRICS[j // 4],
                feature=fields,
                n=n,
                beta=beta[j],
                se=se,
                ci_low=beta[j] - 1.95996398454 * se,
                ci_high=beta[j] + 1.95996398454 * se,
                log_p=logp,
                log_p_bonferroni=logbonf,
                log_p_fdr=logq,
                significant_bonferroni=logbonf < np.log(0.05),
                significant_fdr=logq < np.log(0.05),
                exposure_mean=xm[j],
                exposure_sd=xs[j],
                outcome_mean=ym,
                outcome_sd=ys,
                covariate_rank=rank,
                n_tests_in_family=N_PROTEINS,
            )
        )
        for column in ["p", "p_bonferroni", "p_fdr"]:
            result[column] = result["log_" + column].map(scientific_p)
        rows.append(result)
        print(f"{j + 1}/24 {trait}：Bonferroni显著{int(result.significant_bonferroni.sum())}项。", flush=True)

    results = pd.concat(rows, ignore_index=True)
    results["model"] = "protein z ~ skull z + full covariates; OLS HC3 normal Wald"
    results["correction_scope"] = "within skull region x metric across 2920 proteins"
    results["protein_visit"] = "baseline instance 0; existing random-forest-imputed panel"
    results.to_csv(tables / "protein2920_associations.csv", index=False, float_format="%.12g")


if __name__ == "__main__":
    main()

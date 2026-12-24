import os

_base = os.path.abspath(os.getenv("SKULL_PROJECT", "."))

from pathlib import Path

PROJECT = Path(_base)
SKULL_FILE = PROJECT / "02_data/20_analysis_dataset/skull_analysis_with_covariates.parquet"
DATA = PROJECT / "02_data/21_dxa50_associations"
OUTPUT = PROJECT / "03_results/07_dxa_associations"
REGIONS = ["frontal", "occipital", "left_parietal", "right_parietal"]
METRICS = [
    "thickness_mean_mm",
    "thickness_sd_mm",
    "outer_area_cm2",
    "volume_ml",
    "curvature_outer_core3mm_mean_per_mm",
    "curvature_outer_core3mm_sd_per_mm",
]
TRAITS = [f"{r}_{m}" for m in METRICS for r in REGIONS]
NUMERIC = ["age", "townsend", "bmi", "sleep_duration", "physical_activity", "height_cm", "icv"]
CATEGORICAL = ["gender", "ethnicity", "smoking_status", "drinking_status", "edu_level", "imaging_centre"]
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd
from scipy.linalg import qr
from scipy.special import log_ndtr, stdtr, betaln


def scientific_p(logp):

    power = logp / np.log(10)
    exponent = int(np.floor(power))
    return f"{10 ** (power - exponent):.8f}e{exponent:+d}"


def partial_log_p(r, df):

    p = 2 * stdtr(df, -abs(r) * np.sqrt(df / ((1 - r) * (1 + r))))
    if p > 1e-250:
        return np.log(p)
    a, x = df / 2, 1 - r * r
    term = total = 1.0
    k = 0
    while term > total * 1e-15 * (1 - x):
        term *= x * (a + k) * (k + 0.5) / ((a + k + 1) * (k + 1))
        total += term
        k += 1
    return a * np.log1p(-r * r) - np.log(a) - betaln(a, 0.5) + np.log(total)


def corrected(frame, log_column, prefix):

    frame[prefix + "p"] = frame[log_column].map(scientific_p)
    frame[prefix + "log_p_bonferroni"] = np.minimum(0, frame[log_column] + np.log(50))
    frame[prefix + "p_bonferroni"] = frame[prefix + "log_p_bonferroni"].map(scientific_p)
    for _, group in frame.groupby("exposure", sort=False):
        ordered = group[log_column].sort_values()
        logs = ordered.to_numpy() + np.log(50) - np.log(np.arange(1, 51))
        frame.loc[ordered.index, prefix + "log_p_fdr"] = np.minimum(
            0, np.minimum.accumulate(logs[::-1])[::-1]
        )
    frame[prefix + "p_fdr"] = frame[prefix + "log_p_fdr"].map(scientific_p)
    frame[prefix + "significant_bonferroni"] = frame[prefix + "log_p_bonferroni"] < np.log(0.05)
    frame[prefix + "significant_fdr"] = frame[prefix + "log_p_fdr"] < np.log(0.05)


def main():
    tables = OUTPUT / "02_main_tables"
    tables.mkdir(parents=True, exist_ok=True)
    dxa = pd.read_parquet(DATA / "dxa50_instance2.parquet")
    dictionary = pd.read_csv(DATA / "dxa50_dictionary.csv").sort_values("display_order")
    skull = pd.read_parquet(SKULL_FILE).set_index("eid")
    skull.index = skull.index.astype(str)
    base = skull.dropna(subset=TRAITS + NUMERIC + CATEGORICAL)
    rows = []
    for entry in dictionary.to_dict("records"):
        feature = entry["feature"]
        values = dxa.loc[base.index, feature].dropna()
        frame = base.loc[values.index]
        n = len(frame)
        x = frame[TRAITS].to_numpy(float)
        y = values.to_numpy(float)
        xm, xs, ym, ys = x.mean(axis=0), x.std(axis=0, ddof=1), y.mean(), y.std(ddof=1)

        x, y = (x - xm) / xs, (y - ym) / ys
        numeric = frame[NUMERIC].astype(float)
        numeric = (numeric - numeric.mean()) / numeric.std()
        categories = pd.get_dummies(frame[CATEGORICAL].astype("category"), drop_first=True, dtype=float)
        cov = np.column_stack([np.ones(n), numeric.to_numpy(), categories.to_numpy()])
        q, r, _ = qr(cov, mode="economic", pivoting=True)
        rank = np.sum(np.abs(np.diag(r)) > np.finfo(float).eps * max(cov.shape) * abs(r[0, 0]))
        q = q[:, :rank]
        rx, ry = x - q @ (q.T @ x), y - q @ (q.T @ y)
        xx = np.sum(rx * rx, axis=0)
        beta = rx.T @ ry / xx
        residual = ry[:, None] - rx * beta

        leverage = np.sum(q * q, axis=1)[:, None] + rx * rx / xx
        se = np.sqrt(np.sum((rx / xx * residual / (1 - leverage)) ** 2, axis=0))
        logp = np.log(2) + log_ndtr(-np.abs(beta / se))
        partial_r = rx.T @ ry / np.sqrt(xx * np.sum(ry * ry))
        rz = np.arctanh(partial_r)
        rlow, rhigh = np.tanh(rz - 1.96 / np.sqrt(n - rank - 2)), np.tanh(rz + 1.96 / np.sqrt(n - rank - 2))
        for j, trait in enumerate(TRAITS):
            region = REGIONS[j % 4]
            metric = METRICS[j // 4]
            rows.append(
                dict(
                    exposure=trait,
                    region=region,
                    metric=metric,
                    **entry,
                    n=n,
                    beta=beta[j],
                    se=se[j],
                    ci_low=beta[j] - 1.96 * se[j],
                    ci_high=beta[j] + 1.96 * se[j],
                    log_p=logp[j],
                    partial_r=partial_r[j],
                    partial_r_ci_low=rlow[j],
                    partial_r_ci_high=rhigh[j],
                    partial_r_log_p=partial_log_p(partial_r[j], n - rank - 1),
                    exposure_mean=xm[j],
                    exposure_sd=xs[j],
                    outcome_mean=ym,
                    outcome_sd=ys,
                    covariate_rank=int(rank),
                    n_tests_in_family=50,
                )
            )
        print(f"{feature}: N={n}, 完成{len(rows)}/1200项", flush=True)

    results = pd.DataFrame(rows)
    corrected(results, "log_p", "")
    corrected(results, "partial_r_log_p", "partial_r_")
    results["model"] = "DXA z ~ skull z + full covariates; OLS HC3 normal Wald"
    results["correction_scope"] = "within skull region x metric across 50 DXA measures"
    results.to_csv(tables / "dxa50_associations.csv", index=False, float_format="%.10g")
    print(f"完成：{len(results)}项；回归Bonferroni显著{results.significant_bonferroni.sum()}项。", flush=True)


if __name__ == "__main__":
    main()

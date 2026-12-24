import os

_base = os.path.abspath(os.getenv("SKULL_PROJECT", "."))

from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np
import pandas as pd
from scipy import linalg, stats
import mpmath as mp

PROJECT = Path(_base)
RAW = Path(_base + "/inputs/imaging")
INPUT = PROJECT / "02_data/20_analysis_dataset"
PREPARED = PROJECT / "02_data/22_brain24_associations"
OUTPUT = PROJECT / "03_results/08_brain_associations"
NUMERIC = [
    "age",
    "townsend",
    "bmi",
    "sleep_duration",
    "physical_activity",
    "height_cm",
    "icv",
    "25756-2.0",
    "25757-2.0",
    "25758-2.0",
    "25759-2.0",
]
CATEGORICAL = ["gender", "ethnicity", "smoking_status", "drinking_status", "edu_level", "imaging_centre"]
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


def scientific_p(log_p):

    exponent = int(np.floor(log_p / np.log(10)))
    mantissa = np.exp(log_p - exponent * np.log(10))
    return f"{mantissa:.8f}e{exponent:+d}"


def partial_log_p(r, df):

    value = np.log(2) + stats.t.logsf(abs(r) * np.sqrt(df / (1 - r * r)), df)
    if not np.isfinite(value):
        with mp.workdps(50):
            value = float(
                mp.log(mp.betainc(mp.mpf(df) / 2, mp.mpf("0.5"), 0, mp.mpf(str(1 - r * r)), regularized=True))
            )
    return value


def correct_pvalues(result):

    for prefix in ["beta", "partial_r"]:
        for _, indices in result.groupby("trait", sort=False).groups.items():
            log_p = result.loc[indices, f"{prefix}_log_p"].to_numpy()
            m = len(log_p)
            order = np.argsort(log_p)
            q_sorted = np.minimum.accumulate((log_p[order] + np.log(m / np.arange(1, m + 1)))[::-1])[::-1]
            log_q = np.empty(m)
            log_q[order] = np.minimum(q_sorted, 0)
            log_bonf = np.minimum(log_p + np.log(m), 0)
            for suffix, values in [("p", log_p), ("p_bonferroni", log_bonf), ("p_fdr", log_q)]:
                result.loc[indices, f"{prefix}_{suffix}"] = [scientific_p(p) for p in values]
            result.loc[indices, f"{prefix}_log_p_bonferroni"] = log_bonf
            result.loc[indices, f"{prefix}_log_p_fdr"] = log_q
            result.loc[indices, f"{prefix}_significant_bonferroni"] = log_bonf < np.log(0.05)
            result.loc[indices, f"{prefix}_significant_fdr"] = log_q < np.log(0.05)
    return result


def fit_domain(cohort, values, metadata, domain, numeric):

    base = cohort.dropna(subset=numeric + CATEGORICAL + TRAITS)
    rows = []
    for j, feature in enumerate(values.columns):
        data = base.join(values[[feature]]).dropna(subset=[feature])
        x_raw, y_raw = data[TRAITS].to_numpy(float), data[feature].to_numpy(float)
        x = (x_raw - x_raw.mean(0)) / x_raw.std(0, ddof=1)
        y = (y_raw - y_raw.mean()) / y_raw.std(ddof=1)
        cov = data[numeric].astype(float)
        cov = (cov - cov.mean()) / cov.std(ddof=1)
        dummy = pd.get_dummies(data[CATEGORICAL].astype(str), drop_first=True, dtype=float)
        design = np.column_stack([np.ones(len(data)), cov.to_numpy(), dummy.to_numpy()])
        q, triangular, _ = linalg.qr(design, mode="economic", pivoting=True)
        rank = int(
            np.sum(abs(np.diag(triangular)) > np.finfo(float).eps * max(design.shape) * abs(triangular[0, 0]))
        )
        q = q[:, :rank]
        rx, ry = x - q @ (q.T @ x), y - q @ (q.T @ y)
        xx = np.sum(rx * rx, axis=0)
        beta = (rx.T @ ry) / xx
        residual = ry[:, None] - rx * beta
        leverage = np.sum(q * q, axis=1)[:, None] + rx * rx / xx
        se = np.sqrt(np.sum((rx / xx * residual / (1 - leverage)) ** 2, axis=0))
        log_p = np.log(2) + stats.norm.logsf(abs(beta / se))
        r = (rx.T @ ry) / np.sqrt(xx * np.dot(ry, ry))
        n, df = len(data), len(data) - rank - 1
        fisher = np.arctanh(r)
        r_low, r_high = (
            np.tanh(fisher - 1.95996398454 / np.sqrt(n - rank - 2)),
            np.tanh(fisher + 1.95996398454 / np.sqrt(n - rank - 2)),
        )
        for k, trait in enumerate(TRAITS):
            metric, region = METRICS[k // 4], REGIONS[k % 4]
            rows.append(
                dict(
                    domain=domain,
                    trait=trait,
                    skull_region=region,
                    skull_metric=metric,
                    feature=feature,
                    n=n,
                    covariate_rank=rank,
                    residual_df=df,
                    beta=beta[k],
                    beta_se=se[k],
                    beta_ci_low=beta[k] - 1.95996398454 * se[k],
                    beta_ci_high=beta[k] + 1.95996398454 * se[k],
                    beta_log_p=log_p[k],
                    partial_r=r[k],
                    partial_r_ci_low=r_low[k],
                    partial_r_ci_high=r_high[k],
                    partial_r_log_p=partial_log_p(r[k], df),
                    skull_sd=x_raw[:, k].std(ddof=1),
                    idp_sd=y_raw.std(ddof=1),
                )
            )
        if (j + 1) % 20 == 0:
            print(f"{domain}: {j + 1}/{len(values.columns)} IDP 已完成，当前 N={n}", flush=True)
    result = correct_pvalues(pd.DataFrame(rows)).merge(metadata, on="feature", how="left")
    result.to_csv(OUTPUT / "02_main_tables" / f"{domain}_associations.csv", index=False, float_format="%.12g")


def main():
    (OUTPUT / "02_main_tables").mkdir(parents=True, exist_ok=True)
    brain = pd.read_parquet(PREPARED / "structural_idps.parquet")
    ica = pd.read_parquet(PREPARED / "ica_fullcor_idps.parquet")
    cohort = pd.read_parquet(INPUT / "skull_analysis_with_covariates.parquet")
    cohort["eid"] = cohort.eid.astype(str)
    cohort = cohort.set_index("eid")
    fields = NUMERIC[-4:] + ["25006-2.0", "25741-2.0"]
    extra = pd.read_csv(RAW / "brainimg_cov.csv", usecols=["eid"] + fields, dtype={"eid": str}).set_index(
        "eid"
    )
    cohort = cohort.join(extra)
    cohort["grey_matter_volume"] = cohort["25006-2.0"].where(cohort["25006-2.0"] > 0)
    cohort["resting_head_motion"] = cohort["25741-2.0"].where(cohort["25741-2.0"] >= 0)
    metadata = pd.read_csv(PREPARED / "brain_idp_dictionary.csv")
    fit_domain(cohort, brain, metadata, "structural", NUMERIC)
    edges = pd.read_csv(PREPARED / "ica_edge_dictionary.csv")
    fit_domain(cohort, ica, edges, "ica", NUMERIC + ["grey_matter_volume", "resting_head_motion"])


if __name__ == "__main__":
    main()

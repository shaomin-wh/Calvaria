import os

_base = os.path.abspath(os.getenv("SKULL_PROJECT", "."))

from pathlib import Path

PROJECT = Path(_base)
INPUT = PROJECT / "02_data/20_analysis_dataset/skull_analysis_with_covariates.parquet"
OUTPUT = PROJECT / "03_results/04_morphology_age_sex"
AGE_REFERENCE = 65.0
REGIONS = ["frontal", "occipital", "left_parietal", "right_parietal"]
METRICS = [
    "thickness_mean_mm",
    "thickness_sd_mm",
    "outer_area_cm2",
    "volume_ml",
    "curvature_outer_core3mm_mean_per_mm",
    "curvature_outer_core3mm_sd_per_mm",
]
NUMERIC = ["townsend", "bmi", "sleep_duration", "physical_activity", "height_cm", "icv"]
CATEGORICAL = ["ethnicity", "smoking_status", "drinking_status", "edu_level", "imaging_centre"]
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline
from scipy.linalg import null_space, qr, solve_triangular
from scipy.special import log_ndtr, gammaln


class AgeSpline:
    def __init__(self, age):
        self.mean, self.sd = np.mean(age), np.std(age)
        self.knots = np.quantile(age, [0.05, 0.23, 0.41, 0.59, 0.77, 0.95])
        self.zknots = (self.knots - self.mean) / self.sd
        self.spline = CubicSpline(self.zknots, np.eye(6), bc_type="natural")
        self.rotation = null_space(np.stack([np.ones(6), self.zknots]))
        original = self.raw_basis(age)
        linear = np.column_stack([np.ones(len(age)), original[:, 0]])

        self.projection = np.linalg.lstsq(linear, original[:, 1:], rcond=None)[0]

    def raw_basis(self, age):
        z = (np.asarray(age) - self.mean) / self.sd
        end = np.clip(z, self.zknots[0], self.zknots[-1])

        values = self.spline(end) + (z - end)[:, None] * self.spline(end, 1)
        return np.column_stack([z, values @ self.rotation])

    def basis(self, age):
        original = self.raw_basis(age)
        linear = np.column_stack([np.ones(len(original)), original[:, 0]])
        return np.column_stack([original[:, 0], original[:, 1:] - linear @ self.projection])


def chi_square_logsf(statistic, degrees):

    if statistic == 0:
        return 0.0
    x = statistic / 2
    a = 0.5 if degrees % 2 else 1.0
    value = np.log(2) + log_ndtr(-np.sqrt(statistic)) if degrees % 2 else -x
    while a < degrees / 2:
        value = np.logaddexp(value, a * np.log(x) - x - gammaln(a + 1))
        a += 1
    return float(value)


def scientific_p(logp):

    value = logp / np.log(10)
    exponent = int(np.floor(value))
    return f"{10.0 ** (value - exponent):.8f}e{exponent:+d}"


def correct(frame):

    frame["p_raw"] = frame.log_p.map(scientific_p)
    frame["p"] = np.minimum(0, frame.log_p + np.log(24)).map(scientific_p)
    return frame


def main():
    tables = OUTPUT / "02_main_tables"
    curves = OUTPUT / "03_supplementary/predictions"
    materials = OUTPUT / "03_supplementary/materials"
    for folder in [tables, curves, materials]:
        folder.mkdir(parents=True, exist_ok=True)
    source = pd.read_parquet(INPUT).set_index("eid")

    base = source.dropna(subset=["age", "gender"] + NUMERIC + CATEGORICAL)
    spline = AgeSpline(base.age.to_numpy())
    center = spline.basis([AGE_REFERENCE])
    predictions, coefficients, terms = [], [], []
    inclusion = source[["age", "gender"]].copy()

    for region in REGIONS:
        for metric in METRICS:
            outcome = f"{region}_{metric}"
            data = base.dropna(subset=[outcome])
            y = data[outcome].to_numpy(float)
            n, ysd = len(y), y.std(ddof=1)
            inclusion[outcome] = inclusion.index.isin(data.index)

            numeric = (data[NUMERIC] - data[NUMERIC].mean()) / data[NUMERIC].std()
            factors = pd.get_dummies(data[CATEGORICAL].astype("category"), drop_first=True, dtype=float)
            cov = pd.concat([pd.Series(1.0, index=data.index, name="intercept"), numeric, factors], axis=1)
            _, r, pivots = qr(cov.to_numpy(), mode="economic", pivoting=True)
            cov = cov.iloc[:, np.sort(pivots[: np.linalg.matrix_rank(r)])]
            age = spline.basis(data.age.to_numpy()) - center
            sex = data.gender.to_numpy(float) - 0.5

            x = np.column_stack([cov.to_numpy(), sex, age, sex[:, None] * age])
            q, r = qr(x, mode="economic")
            inverse_r = solve_triangular(r, np.eye(r.shape[0]))
            inverse = inverse_r @ inverse_r.T
            beta = solve_triangular(r, q.T @ y)
            fitted, leverage = x @ beta, np.sum(q * q, axis=1)
            residual = y - fitted

            weighted = x * (residual / (1 - leverage))[:, None]
            covariance = inverse @ (weighted.T @ weighted) @ inverse
            size, start = x.shape[1], cov.shape[1] + 1
            identity = dict(
                region=region,
                metric=metric,
                outcome=outcome,
                n=n,
                n_female=int((sex < 0).sum()),
                n_male=int((sex > 0).sum()),
                outcome_sd=ysd,
            )
            eye = np.eye(size)
            age_rows, interaction_rows = eye[start : start + 5], eye[start + 5 : start + 10]
            female_rows, male_rows = age_rows - 0.5 * interaction_rows, age_rows + 0.5 * interaction_rows

            term_matrices = {
                "age_main": age_rows,
                "age_main_linear": age_rows[:1],
                "age_main_nonlinear": age_rows[1:],
                "sex_main": eye[start - 1 : start],
                "age_sex_interaction": interaction_rows,
                "age_sex_interaction_linear": interaction_rows[:1],
                "age_sex_interaction_nonlinear": interaction_rows[1:],
                "female_linear": female_rows[:1],
                "female_nonlinear": female_rows[1:],
                "male_linear": male_rows[:1],
                "male_nonlinear": male_rows[1:],
            }
            for term, matrix in term_matrices.items():
                contrast = matrix @ beta
                contrast_cov = matrix @ covariance @ matrix.T
                degrees = len(matrix)
                statistic = float(contrast @ np.linalg.solve(contrast_cov, contrast))
                raw, low, high = np.nan, np.nan, np.nan
                scale = "not applicable: joint Wald test"
                if degrees == 1:
                    raw = float(contrast[0])
                    se = np.sqrt(contrast_cov[0, 0])
                    low, high = raw - 1.96 * se, raw + 1.96 * se
                    scale = "outcome SD per age SD"
                    if term == "sex_main":
                        scale = "outcome SD: male minus female"
                    elif term == "age_sex_interaction_linear":
                        scale = "male minus female difference in outcome SD per age SD"

                terms.append(
                    dict(
                        **identity,
                        term=term,
                        df=degrees,
                        wald_statistic=statistic,
                        beta_raw=raw,
                        ci_low_raw=low,
                        ci_high_raw=high,
                        beta=raw / ysd,
                        ci_low=low / ysd,
                        ci_high=high / ysd,
                        beta_scale=scale,
                        log_p=chi_square_logsf(statistic, degrees),
                    )
                )

            reference = cov.mean().to_numpy()
            for sex_name, code in [("female", 0), ("male", 1)]:
                selected = data.loc[data.gender.eq(code)]
                lo, hi = selected.age.quantile([0.01, 0.99])
                grid = np.unique(
                    np.r_[np.linspace(selected.age.min(), selected.age.max(), 321), lo, hi, AGE_REFERENCE]
                )
                b = spline.basis(grid) - center
                design = np.column_stack(
                    [np.tile(reference, (len(grid), 1)), np.full(len(grid), code - 0.5), b, (code - 0.5) * b]
                )
                mean = design @ beta
                se = np.sqrt(np.maximum(0, np.einsum("ij,ij->i", design @ covariance, design)))
                predictions.append(
                    pd.DataFrame(
                        dict(
                            **identity,
                            sex=sex_name,
                            age=grid,
                            predicted=mean,
                            ci_low=mean - 1.96 * se,
                            ci_high=mean + 1.96 * se,
                            display=(grid >= lo) & (grid <= hi),
                            n_sex=len(selected),
                        )
                    )
                )

            parameter_names = (
                cov.columns.tolist()
                + ["sex_at65"]
                + [f"age_basis_{i}" for i in range(5)]
                + [f"age_sex_basis_{i}" for i in range(5)]
            )
            for j, parameter in enumerate(parameter_names):
                parameter_se = np.sqrt(covariance[j, j])
                coefficients.append(
                    dict(
                        outcome=outcome,
                        parameter=parameter,
                        beta=beta[j],
                        se_hc3=parameter_se,
                        beta_standardized=beta[j] / ysd,
                        se_hc3_standardized=parameter_se / ysd,
                        outcome_sd=ysd,
                    )
                )
            print(
                f"{outcome}: N={n}; single Gaussian additive model, 5 age + 5 age-sex basis terms", flush=True
            )

    terms_table = correct(pd.DataFrame(terms))

    effect_columns = [
        "df",
        "wald_statistic",
        "beta",
        "ci_low",
        "ci_high",
        "beta_scale",
        "beta_raw",
        "ci_low_raw",
        "ci_high_raw",
        "log_p",
        "p_raw",
        "p",
    ]
    primary = terms_table[["region", "metric", "outcome", "term", "n", "outcome_sd"] + effect_columns]
    primary.to_csv(tables / "gam_effects.csv", index=False)
    pd.concat(predictions).to_csv(curves / "age_predictions.csv", index=False)
    pd.DataFrame(coefficients).to_csv(materials / "gam_coefficients.csv", index=False)
    inclusion.to_csv(materials / "gam_included_participants.csv.gz")


if __name__ == "__main__":
    main()

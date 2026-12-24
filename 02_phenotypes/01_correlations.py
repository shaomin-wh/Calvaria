import os

_base = os.path.abspath(os.getenv("SKULL_PROJECT", "."))

from pathlib import Path
from decimal import Decimal

PROJECT = Path(_base)
INPUT = PROJECT / "02_data/20_analysis_dataset/skull_morphometry_valid.csv"
OUTPUT = PROJECT / "03_results/04_morphology_age_sex"
TABLES = OUTPUT / "02_main_tables"
SUPP = OUTPUT / "03_supplementary"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr
from scipy.special import betaln, stdtr

REGIONS = ["frontal", "occipital", "left_parietal", "right_parietal"]
METRICS = [
    "thickness_mean_mm",
    "thickness_sd_mm",
    "outer_area_cm2",
    "volume_ml",
    "curvature_outer_core3mm_mean_per_mm",
    "curvature_outer_core3mm_sd_per_mm",
]
COLS = [f"{r}_{m}" for m in METRICS for r in REGIONS]


def correlation_log10_p(r, n):

    p = 2 * stdtr(n - 2, -abs(r) * np.sqrt((n - 2) / ((1 - r) * (1 + r))))
    if p > 1e-250:
        return np.log10(p)

    a, x = (n - 2) / 2, 1 - r * r
    term = total = 1.0
    k = 0
    while term > total * 1e-15 * (1 - x):
        term *= x * (a + k) * (k + 0.5) / ((a + k + 1) * (k + 1))
        total += term
        k += 1
    return (a * np.log1p(-r * r) - np.log(a) - betaln(a, 0.5) + np.log(total)) / np.log(10)


def scientific_p(log10_p):

    exponent = int(np.floor(log10_p))
    return f"{Decimal(str(10 ** (log10_p - exponent))).scaleb(exponent):.6e}"


def export_correlations(tests):

    source = tests[["first", "second", "n"]].copy()
    count = len(tests)
    for method in ["spearman", "pearson"]:
        values = np.array([correlation_log10_p(r, n) for r, n in zip(tests[f"{method}_r"], tests.n)])
        order = np.argsort(values)
        fdr = np.empty(count)
        fdr[order] = np.minimum(
            0, np.minimum.accumulate((values[order] + np.log10(count / np.arange(1, count + 1)))[::-1])[::-1]
        )
        for suffix, logs in [
            ("", values),
            ("_bonferroni", np.minimum(0, values + np.log10(count))),
            ("_fdr", fdr),
        ]:
            column = f"{method}_p{suffix}"
            tests[column] = [scientific_p(value) for value in logs]
            source[column + "_log10"] = logs
    tests["n_tests_in_family"] = count
    tests.to_csv(TABLES / "correlations_unique_pairs.csv", index=False)
    source.to_csv(SUPP / "statistics/correlation_log10_p.csv", index=False)


def main():
    for folder in (TABLES, SUPP / "tables", SUPP / "statistics"):
        folder.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(INPUT, dtype={"eid": str})
    data = frame[COLS]
    assert frame.eid.is_unique and np.isfinite(data.to_numpy()).all()
    n = len(data)
    rho, p = spearmanr(data)
    pearson = data.corr(method="pearson")
    pd.DataFrame(rho, index=COLS, columns=COLS).to_csv(SUPP / "statistics/spearman_24x24.csv")
    pearson.to_csv(SUPP / "tables/pearson_24x24.csv")
    rows = []
    for i, first in enumerate(COLS):
        for j in range(i + 1, len(COLS)):
            second = COLS[j]
            pr, pp = pearsonr(data[first], data[second])
            rows.append(
                dict(
                    first=first,
                    second=second,
                    n=n,
                    spearman_r=rho[i, j],
                    spearman_p=p[i, j],
                    pearson_r=pr,
                    pearson_p=pp,
                )
            )
    tests = pd.DataFrame(rows)
    export_correlations(tests)


if __name__ == "__main__":
    main()

import os

_base = os.path.abspath(os.getenv("SKULL_PROJECT", "."))

from pathlib import Path

import subprocess

PROJECT = Path(_base)
DATA = PROJECT / "02_data/25_disease_associations"
OUTPUT = PROJECT / "03_results/09_disease_associations"
RSCRIPT = "Rscript"
WORKERS = 8
MIN_CASES = 20
MIN_TOTAL_DATED_CASES = 100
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
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd
from scipy.linalg import qr
from scipy.special import log_ndtr


def scientific_p(logp):
    exponent = int(np.floor(logp / np.log(10)))
    return f"{np.exp(logp - exponent * np.log(10)):.8f}e{exponent:+d}"


def sample(cohort, first, unknown, metadata, analysis):

    before, same = first.lt(cohort.imaging_date), first.eq(cohort.imaging_date)
    sex = pd.Series(True, index=cohort.index)
    if metadata.male_only:
        sex = cohort.gender.astype(float).eq(1)
    if metadata.female_only:
        sex = cohort.gender.astype(float).eq(0)
    if analysis == "prevalent":
        use = sex & ~same & (~unknown | before)
        disease = before.astype(int)
    else:
        use = sex & ~before & ~same & ~unknown & cohort.censor_date.gt(cohort.imaging_date)
        disease = (first.gt(cohort.imaging_date) & first.le(cohort.censor_date)).astype(int)
    n, cases = int(use.sum()), int(disease[use].sum())
    count = dict(
        n=n,
        n_cases=cases,
        n_controls=n - cases,
        excluded_unknown=int((sex & unknown & ~before).sum()),
        excluded_same_day=int((sex & same).sum()),
        excluded_prevalent=int((sex & before).sum()) if analysis == "incident" else 0,
        sex_restriction="male" if metadata.male_only else ("female" if metadata.female_only else "none"),
        low_event_exploratory=cases < 100,
        status="eligible"
        if cases >= MIN_CASES and n - cases >= 20 and n >= 500
        else "insufficient_cases_events_or_controls",
    )
    if not metadata.source_complete:
        count["status"] = "incomplete_source_mapping"
    return use, disease, count


def fit_prevalent(frame, disease):

    raw = frame[TRAITS].to_numpy(float)
    means, sds = raw.mean(0), raw.std(0, ddof=1)
    y, x = (raw - means) / sds, disease.to_numpy(float)
    numeric = frame[NUMERIC].astype(float)
    numeric = (numeric - numeric.mean()) / numeric.std(ddof=1)
    dummy = pd.get_dummies(frame[CATEGORICAL].astype("category"), drop_first=True, dtype=float)
    cov = np.column_stack([np.ones(len(frame)), numeric.to_numpy(), dummy.to_numpy()])
    q, r, _ = qr(cov, mode="economic", pivoting=True)
    rank = int(np.sum(abs(np.diag(r)) > np.finfo(float).eps * max(cov.shape) * abs(r[0, 0])))
    q = q[:, :rank]
    rx, ry = x - q @ (q.T @ x), y - q @ (q.T @ y)
    xx = rx @ rx
    beta = rx @ ry / xx
    residual = ry - rx[:, None] * beta
    leverage = np.sum(q * q, axis=1) + rx * rx / xx
    se = np.sqrt(np.sum((residual * (rx / xx / (1 - leverage))[:, None]) ** 2, axis=0))
    logp = np.log(2) + log_ndtr(-np.abs(beta / se))
    return beta, se, logp, means, sds, rank


def save_results(rows, metadata, analysis):

    m = len(metadata)
    result = pd.DataFrame(rows)
    for _, indices in result.groupby("exposure", sort=False).groups.items():
        valid = result.loc[indices, "log_p"].dropna().sort_values()
        logq = valid.to_numpy() + np.log(m / np.arange(1, len(valid) + 1))
        result.loc[valid.index, "log_p_fdr"] = np.minimum(0, np.minimum.accumulate(logq[::-1])[::-1])
    result["log_p_bonferroni"] = np.minimum(0, result.log_p + np.log(m))
    for column in ["p", "p_bonferroni", "p_fdr"]:
        result[column] = result["log_" + column].map(lambda x: scientific_p(x) if pd.notna(x) else np.nan)
    result["significant_bonferroni"] = result.log_p_bonferroni < np.log(0.05)
    result["significant_fdr"] = result.log_p_fdr < np.log(0.05)
    result["n_tests_in_family"] = m
    result["correction_scope"] = (
        f"{m} selected diseases within skull trait and analysis; failed or ineligible fits retained"
    )
    result["analysis"] = analysis
    result["model"] = (
        "skull z ~ disease binary + full covariates; OLS HC3"
        if analysis == "prevalent"
        else ("Surv(time,event) ~ skull z + covariates; Cox Efron; centre x ethnicity strata")
    )
    result["predictor_role"] = "disease binary 0/1" if analysis == "prevalent" else "skull per 1 SD"
    result["outcome_role"] = "skull z" if analysis == "prevalent" else "incident disease time/event"
    result["effect_unit"] = (
        "skull SD difference: case minus no prior disease record"
        if analysis == "prevalent"
        else "HR per skull SD"
    )
    result = result.merge(metadata, on="feature", how="left")
    result.to_csv(
        OUTPUT / "02_main_tables" / f"{analysis}_associations.csv", index=False, float_format="%.12g"
    )
    print(
        f"{analysis}完成：计划{len(result)}项，可估计{result.status.eq('ok').sum()}项，"
        f"Bonferroni显著{result.significant_bonferroni.sum()}项。",
        flush=True,
    )


R_COX = r"""
library(survival)
args <- commandArgs(trailingOnly=TRUE)
input <- args[1]; output <- args[2]; workers <- as.integer(args[3])
base <- read.csv(gzfile(file.path(input,"cox_model_cohort.csv.gz")),check.names=FALSE)
times <- read.csv(gzfile(file.path(input,"cox_time_days.csv.gz")),check.names=FALSE)
events <- read.csv(gzfile(file.path(input,"cox_events.csv.gz")),check.names=FALSE)
jobs <- read.csv(file.path(input,"cox_jobs.csv"),check.names=FALSE)
traits <- read.csv(file.path(input,"skull_trait_order.csv"),stringsAsFactors=FALSE)$exposure
numeric <- c("age","townsend","bmi","sleep_duration","physical_activity","height_cm","icv")
categorical <- c("gender","smoking_status","drinking_status","edu_level")
for (v in categorical) base[[v]] <- factor(base[[v]])
base$stratum <- interaction(base$imaging_centre,base$ethnicity,drop=TRUE)
rhs <- paste(c("skull",numeric,categorical,"strata(stratum)"),collapse=" + ")
formula <- as.formula(paste("Surv(time,event) ~",rhs))
fit_disease <- function(feature) {
    use <- which(!is.na(times[[feature]]))
    d <- base[use,,drop=FALSE]
    d$time <- times[[feature]][use]; d$event <- events[[feature]][use]
    for (v in numeric) d[[v]] <- as.numeric(scale(d[[v]]))
    rows <- vector("list",length(traits))
    for (j in seq_along(traits)) {
        raw <- d[[traits[j]]]; d$skull <- as.numeric(scale(raw))
        warnings <- character()
        fit <- tryCatch(withCallingHandlers(
            coxph(formula,data=d,ties="efron",singular.ok=TRUE,
                  control=coxph.control(iter.max=50)),
            warning=function(w) { warnings <<- c(warnings,conditionMessage(w)); invokeRestart("muffleWarning") }),
            error=function(e) e)
        status <- "ok"; b <- se <- logp <- NA_real_
        if (inherits(fit,"error")) {
            status <- "model_error"; warnings <- c(warnings,conditionMessage(fit))
        } else if (any(grepl("infinite|converg|iteration",warnings,ignore.case=TRUE))) {
            status <- "not_converged"
        } else {
            b <- unname(coef(fit)["skull"])
            se <- sqrt(vcov(fit)["skull","skull"])
            if (!is.finite(b) || !is.finite(se) || se <= 0) {
                status <- "not_estimable"; b <- se <- NA_real_
            } else logp <- log(2)+pnorm(-abs(b/se),log.p=TRUE)
        }
        rows[[j]] <- data.frame(feature=feature,exposure=traits[j],status=status,
            beta=b,se=se,ci_low=b-qnorm(.975)*se,ci_high=b+qnorm(.975)*se,log_p=logp,
            hazard_ratio=exp(b),hr_ci_low=exp(b-qnorm(.975)*se),hr_ci_high=exp(b+qnorm(.975)*se),
            skull_mean=mean(raw),skull_sd=sd(raw),fit_warning=paste(unique(warnings),collapse="; "))
    }
    result <- do.call(rbind,rows)
    cat(feature,":",sum(result$status=="ok"),"/",length(traits),"models\n")
    result
}
results <- parallel::mclapply(jobs$feature,fit_disease,mc.cores=workers,mc.preschedule=FALSE)
write.csv(do.call(rbind,results),file.path(output,"cox_estimates.csv"),row.names=FALSE,na="")
"""


def main():
    tables = OUTPUT / "02_main_tables"
    materials = OUTPUT / "03_supplementary/materials"
    for folder in [tables, materials]:
        folder.mkdir(parents=True, exist_ok=True)
    metadata = pd.read_csv(DATA / "phecode_metadata.csv")
    cohort = pd.read_parquet(DATA / "disease_model_cohort.parquet")
    first = pd.read_parquet(DATA / "phecode_first_dates.parquet")
    unknown = pd.read_parquet(DATA / "phecode_date_unknown.parquet")
    first, unknown = first.reindex(cohort.index), unknown.reindex(cohort.index)

    selection = []
    for entry in metadata.itertuples(index=False):
        sex = pd.Series(True, index=cohort.index)
        if entry.male_only:
            sex = cohort.gender.astype(float).eq(1)
        if entry.female_only:
            sex = cohort.gender.astype(float).eq(0)
        dated = first[entry.feature]
        prior = dated.lt(cohort.imaging_date)
        later = dated.gt(cohort.imaging_date) & dated.le(cohort.censor_date)
        total_cases = int((sex & dated.notna()).sum())
        selection.append(
            dict(
                feature=entry.feature,
                n_all_dated_cases=total_cases,
                n_pre_cases=int((sex & prior).sum()),
                n_post_events=int((sex & later & ~unknown[entry.feature]).sum()),
                n_same_day=int((sex & dated.eq(cohort.imaging_date)).sum()),
                n_unknown_any=int((sex & unknown[entry.feature]).sum()),
                selected=entry.source_complete and total_cases > MIN_TOTAL_DATED_CASES,
            )
        )
    selection = metadata.merge(pd.DataFrame(selection), on="feature")
    metadata = selection.loc[selection.selected].copy()
    pd.DataFrame({"exposure": TRAITS}).to_csv(DATA / "skull_trait_order.csv", index=False)
    print(f"疾病模型共同基础样本N={len(cohort)}，计划{len(metadata)}病×24指标×2类模型。", flush=True)
    all_rows = {"prevalent": [], "incident": []}
    time_columns, event_columns, jobs = {}, {}, []
    for analysis in ["prevalent", "incident"]:
        counts = []
        for entry in metadata.itertuples(index=False):
            code = entry.feature
            use, disease, count = sample(cohort, first[code], unknown[code], entry, analysis)
            counts.append(dict(feature=code, **count))
            subset = cohort.loc[use]
            if analysis == "prevalent" and count["status"] == "eligible":
                beta, se, logp, means, sds, rank = fit_prevalent(subset, disease[use])
                for j, trait in enumerate(TRAITS):
                    all_rows[analysis].append(
                        dict(
                            count,
                            feature=code,
                            exposure=trait,
                            region=REGIONS[j % 4],
                            metric=METRICS[j // 4],
                            status="ok",
                            beta=beta[j],
                            se=se[j],
                            ci_low=beta[j] - 1.95996398454 * se[j],
                            ci_high=beta[j] + 1.95996398454 * se[j],
                            log_p=logp[j],
                            skull_mean=means[j],
                            skull_sd=sds[j],
                            covariate_rank=rank,
                        )
                    )
            elif analysis == "incident" and count["status"] == "eligible":
                end = subset.censor_date.copy()
                event = disease[use]
                end.loc[event.eq(1)] = first.loc[event.index[event.eq(1)], code]
                days = (end - subset.imaging_date).dt.days.astype(float)
                time_columns[code], event_columns[code] = (
                    days.reindex(cohort.index),
                    event.reindex(cohort.index),
                )
                count["followup_median_years"] = days.median() / 365.25
                count["person_years"] = days.sum() / 365.25
                jobs.append(dict(feature=code, **count))
            else:
                for j, trait in enumerate(TRAITS):
                    all_rows[analysis].append(
                        dict(
                            count,
                            feature=code,
                            exposure=trait,
                            region=REGIONS[j % 4],
                            metric=METRICS[j // 4],
                            beta=np.nan,
                            se=np.nan,
                            ci_low=np.nan,
                            ci_high=np.nan,
                            log_p=np.nan,
                        )
                    )
    save_results(all_rows["prevalent"], metadata, "prevalent")
    cohort[TRAITS + NUMERIC + CATEGORICAL].to_csv(DATA / "cox_model_cohort.csv.gz", index=False)
    pd.DataFrame(time_columns).to_csv(DATA / "cox_time_days.csv.gz", index=False)
    pd.DataFrame(event_columns).to_csv(DATA / "cox_events.csv.gz", index=False)
    pd.DataFrame(jobs).to_csv(DATA / "cox_jobs.csv", index=False)
    subprocess.run([RSCRIPT, "-e", R_COX, str(DATA), str(materials), str(WORKERS)], check=True)
    estimates = pd.read_csv(materials / "cox_estimates.csv").merge(
        pd.DataFrame(jobs).drop(columns="status"), on="feature"
    )
    trait_info = pd.DataFrame(
        {"exposure": TRAITS, "region": REGIONS * len(METRICS), "metric": np.repeat(METRICS, len(REGIONS))}
    )
    estimates = estimates.merge(trait_info, on="exposure")
    all_rows["incident"].extend(estimates.to_dict("records"))
    save_results(all_rows["incident"], metadata, "incident")


if __name__ == "__main__":
    main()

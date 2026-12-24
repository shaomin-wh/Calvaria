#!/usr/bin/env Rscript
suppressPackageStartupMessages({library(data.table); library(coloc)})
setDTthreads(1)
root <- Sys.getenv("COLOC_ROOT", file.path(Sys.getenv("SKULL_PROJECT", getwd()), "gwas/10_colocalization"))
args <- commandArgs(TRUE)
meta <- fread(Sys.getenv("COLOC_TRAITS_CSV", file.path(root, "02_data/metadata/analysis_traits.csv")))
region_file <- if(length(args)>1) args[2] else Sys.getenv("COLOC_REGIONS", file.path(root, "02_data/metadata/regions_to_run.tsv"))
reg <- fread(region_file)[as.integer(args[1])+1L]
rid <- reg$region_id
meta <- meta[domain!="skull" | trait==reg$skull_trait]
out <- file.path(Sys.getenv("COLOC_RESULTS_DIR", file.path(root, "03_results/02_regions")), rid)
dir.create(out, recursive=TRUE, showWarnings=FALSE)
tmp <- file.path(Sys.getenv("TMPDIR", "/tmp"), rid)
dir.create(tmp, recursive=TRUE, showWarnings=FALSE)
tabix <- file.path(Sys.getenv("SKULL_PROJECT", getwd()), "software/bin/tabix")
priors <- c(1e-6, 1e-5, 5e-5)
cols <- c("CHR", "BP", "SNP", "A1", "A2", "BETA", "SE", "EAF", "N", "SOURCE_BP", "LOG10P")
message(rid, " start ", Sys.time())

read_region <- function(trait) {
  z <- system2(tabix, c(shQuote(file.path(root, "02_data/normalized", paste0(trait, ".tsv.gz"))),
                      sprintf("%s:%s-%s", reg$CHR, reg$start+1, reg$end)), stdout=TRUE)
  if (!length(z)) return(as.data.table(setNames(replicate(length(cols), numeric(), simplify=FALSE), cols)))
  x <- fread(text=paste(z, collapse="\n"), header=FALSE, col.names=cols)
  setkey(x, SNP)
  x
}
dat <- setNames(lapply(meta$trait, read_region), meta$trait)
local <- rbindlist(lapply(meta$trait, function(t) {
  d <- dat[[t]]
  data.table(trait=t, n=nrow(d), max_log10p=if(nrow(d)) max(d$LOG10P) else -Inf,
             lead=if(nrow(d)) d$SNP[which.max(d$LOG10P)] else NA_character_)
}))
local <- merge(local, meta[, .(trait, domain, sdY)], by="trait")
fwrite(local, file.path(out, "trait_region_summary.csv"))

dataset <- function(d, t) list(beta=d$BETA, varbeta=d$SE^2, snp=d$SNP, position=d$BP,
                              type="quant", N=median(d$N), sdY=meta[trait==t, sdY])
bf <- setNames(lapply(meta$trait, function(t) {
  d <- dat[[t]]
  if (!nrow(d)) return(data.table(SNP=character(), lABF=numeric()))
  z <- as.data.table(coloc::process.dataset(dataset(d, t), suffix="x"))
  z <- z[, .(SNP=snp, lABF=lABF.x)]
  setkey(z, SNP)
  z
}), meta$trait)
saveRDS(bf, file.path(tmp, "snp_log_abf.rds"), compress="gzip")
file.copy(file.path(tmp, "snp_log_abf.rds"), file.path(out, "snp_log_abf.rds"), overwrite=TRUE)
a <- reg$skull_trait
external <- meta[domain!="skull", trait]
rows <- vector("list", length(external))
for (i in seq_along(external)) {
  b <- external[i]
  m <- merge(bf[[a]], bf[[b]], by="SNP", suffixes=c("1", "2"))
  base <- data.table(region_id=rid, CHR=reg$CHR, start=reg$start, end=reg$end,
                     skull_trait=a, external_trait=b, domain=meta[trait==b, domain], index_snp=reg$lead_snp,
                     n_snps=nrow(m), n_skull=local[trait==a, n], n_external=local[trait==b, n],
                     skull_max_log10p=local[trait==a, max_log10p], external_max_log10p=local[trait==b, max_log10p],
                     skull_lead=local[trait==a, lead], external_lead=local[trait==b, lead],
                     complex_MHC=reg$CHR==6 & reg$end>25000000 & reg$start<34000000)
  base[, `:=`(overlap_skull=n_snps/n_skull, overlap_external=n_snps/n_external,
               index_snp_retained=index_snp %in% m$SNP,
               skull_lead_retained=skull_lead %in% m$SNP, external_lead_retained=external_lead %in% m$SNP,
               common_skull_max_log10p=if(nrow(m)) max(dat[[a]][m$SNP, LOG10P]) else NA_real_,
               common_external_max_log10p=if(nrow(m)) max(dat[[b]][m$SNP, LOG10P]) else NA_real_)]
  base[, overlap_pass:=pmin(overlap_skull, overlap_external)>=.5]
  rows[[i]] <- tryCatch({
    if (nrow(m)<2) stop("fewer_than_two_common_snps")
    rbindlist(lapply(priors, function(pr) {
      p1 <- coloc:::adjust_prior(1e-4, nrow(m), "p1")
      p2 <- coloc:::adjust_prior(1e-4, nrow(m), "p2")
      p12 <- coloc:::adjust_prior(pr, nrow(m), "p12")
      pp <- coloc:::combine.abf(m$lABF1, m$lABF2, p1, p2, p12, quiet=TRUE)
      z <- cbind(copy(base), as.data.table(as.list(pp)))
      z[, `:=`(p1=p1, p2=p2, p12=p12, requested_p12=pr,
               H4_given_H3_H4=pp[5]/sum(pp[4:5]),
               status=if(overlap_pass) "completed" else "low_overlap",
               reason=if(overlap_pass) "" else "Common SNPs cover less than half of at least one trait")]
      z[, `:=`(PPH4_gt_0_8=pp[5]>.8, PPH4_gt_0_9=pp[5]>.9,
               supported_pph4_0_8=pp[5]>.8 & overlap_pass & index_snp_retained,
               supported_pph4_0_9=pp[5]>.9 & overlap_pass & index_snp_retained)]
      z
    }))
  }, error=function(e) copy(base)[, `:=`(status="failed", reason=conditionMessage(e))])
}
abf <- rbindlist(rows, fill=TRUE)
fwrite(abf, file.path(out, "coloc_abf.csv.gz"))

if (Sys.getenv("COLOC_PILOT", "0")=="1") {
  b <- external[1]
  common <- intersect(dat[[a]]$SNP, dat[[b]]$SNP)
  direct <- coloc.abf(dataset(dat[[a]][common], a), dataset(dat[[b]][common], b), p12=1e-5)
  fast <- unlist(abf[external_trait==b & requested_p12==1e-5, paste0("PP.H", 0:4, ".abf"), with=FALSE])
  message("Pilot direct coloc.abf max posterior difference: ", max(abs(direct$summary[-1]-fast)))
}
fwrite(data.table(region_id=rid, skull_trait=a, abf_pairs=length(external),
                  completed=as.character(Sys.time())), file.path(out, "completed.csv"))
unlink(tmp, recursive=TRUE)
message(rid, " finished ", Sys.time())

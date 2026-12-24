#!/usr/bin/env Rscript
root <- Sys.getenv('PPP_ROOT', file.path(Sys.getenv("SKULL_PROJECT", getwd()), "gwas/11_ukb_ppp"))
skull_root <- file.path(dirname(root), '10_colocalization')
.libPaths(c(file.path(skull_root, '02_data/R_library'),
            file.path(Sys.getenv("SKULL_PROJECT", getwd()), "software/R_library"), .libPaths()))
suppressPackageStartupMessages({library(data.table); library(TwoSampleMR); library(coloc)})
setDTthreads(1)
index <- as.integer(commandArgs(TRUE)[1])
set.seed(20261203L + index)
reg <- fread(file.path(root, '02_data/metadata/cis_regions.csv'))[index+1L]
protein <- reg$protein
meta <- fread(file.path(skull_root, '02_data/metadata/analysis_traits.csv'))[domain=='skull']
out <- file.path(root, '03_results/03_supplementary/protein_parts', protein)
dir.create(out, recursive=TRUE, showWarnings=FALSE)
unlink(file.path(out, 'completed.csv'))
bin <- file.path(Sys.getenv("SKULL_PROJECT", getwd()), "software/bin")
ld <- file.path(Sys.getenv("SKULL_PROJECT", getwd()), "inputs/ld_reference/1000G_EUR_Phase3_plink")
priors <- c(1e-6, 1e-5, 5e-5)
main <- methods <- harmonized <- heterogeneity <- pleiotropy <- loo <- posteriors <- list()
coloc_results <- list()
cat(protein, ' start ', format(Sys.time()), '\n')

p_text <- function(z) vapply(z, function(v) {
  if (!is.finite(v)) return(NA_character_)
  sprintf('%.8fe%+d', 10^(ceiling(v)-v), -as.integer(ceiling(v)))
}, character(1))
add_p <- function(d, egger=FALSE) {
  d[, LOG10P := -(log(2)+pnorm(abs(b/se), lower.tail=FALSE, log.p=TRUE))/log(10)]
  if (egger) d[method=='MR Egger', LOG10P :=
    -(log(2)+pt(abs(b/se), nsnp-2, lower.tail=FALSE, log.p=TRUE))/log(10)]
  d[, pval := p_text(LOG10P)]
  d
}
base_row <- function(t, status) data.table(protein=protein, approved_symbol=reg$approved_symbol,
  skull_trait=t, exposure=protein, outcome=t, direction='protein_to_skull',
  status=status, nsnp=0L, method=NA_character_, b=NA_real_, se=NA_real_,
  ci_lower=NA_real_, ci_upper=NA_real_, LOG10P=NA_real_, pval=NA_character_,
  mean_F=NA_real_, min_F=NA_real_, I2GX=NA_real_,
  exposure_scale='SD_of_inverse_rank_normalized_protein',outcome_unit=meta[trait==t,unit],
  outcome_sdY=meta[trait==t,sdY],
  complex_MHC=reg$CHR==6 & reg$end>=25000000 & reg$start<=34000000,
  overlap_handling='UKB_sample_overlap_possible_not_corrected')
coloc_base <- function(t, status) data.table(protein=protein, skull_trait=t,
  CHR=reg$CHR, start=reg$start, end=reg$end, status=status,
  complex_MHC=reg$CHR==6 & reg$end>=25000000 & reg$start<=34000000,
  overlap_handling='UKB_sample_overlap_possible_not_corrected')
save_parts <- function() {
  objects <- list(MR=main, MR_methods=methods, harmonized=harmonized,
    heterogeneity=heterogeneity, pleiotropy=pleiotropy, leave_one_out=loo,
    coloc=coloc_results, coloc_snp_posterior=posteriors)
  for (name in names(objects)) if(length(objects[[name]]))
    fwrite(rbindlist(objects[[name]], fill=TRUE), file.path(out, paste0(name,'.csv.gz')), na='NA')
  writeLines(c(paste('coloc', packageVersion('coloc')),
    paste('TwoSampleMR', packageVersion('TwoSampleMR'))), file.path(out,'package_versions.txt'))
  if(any(startsWith(rbindlist(main,fill=TRUE)$status,'error:')) ||
     any(startsWith(rbindlist(coloc_results,fill=TRUE)$status,'error:')))
    stop('Pair analysis failed; see MR/coloc status columns')
  fwrite(data.table(protein=protein, finished=as.character(Sys.time())), file.path(out,'completed.csv'))
}

if (!reg$CHR %in% 1:22) {
  for(t in meta$trait) {
    main[[t]] <- base_row(t, 'no_autosomal_cis_outcome')
    coloc_results[[t]] <- coloc_base(t, 'no_autosomal_cis_outcome')
  }
  save_parts()
  quit(save='no', status=0)
}
x <- fread(file.path(root, '02_data/cis', paste0(protein,'.tsv.gz')))
setkey(x, SNP)
if(!nrow(x)) {
  for(t in meta$trait) {
    main[[t]] <- base_row(t,'no_usable_cis_variants')
    coloc_results[[t]] <- coloc_base(t,'no_usable_cis_variants')
  }
  save_parts()
  quit(save='no',status=0)
}

candidate <- x[LOG10P > -log10(5e-8) & (BETA/SE)^2 > 10 &
  !paste0(A1,A2) %in% c('AT','TA','CG','GC')]
setorder(candidate, -LOG10P, SNP)
ivs <- candidate[0]
if(nrow(candidate)) {
  candidate[, P_CLUMP := seq_len(.N)/(.N+1)]
  input <- file.path(out, 'clump_candidates.tsv')
  fwrite(candidate, input, sep='\t')
  prefix <- file.path(out, 'clump')
  status <- system2(file.path(bin,'plink'), c('--bfile',
    shQuote(file.path(ld,paste0('1000G.EUR.QC.',reg$CHR))), '--clump',shQuote(input),
    '--clump-snp-field SNP --clump-field P_CLUMP --clump-p1 1 --clump-p2 1',
    '--clump-r2 0.001 --clump-kb 10000 --threads 1 --out',shQuote(prefix)),
    stdout=file.path(out,'clump_stdout.log'), stderr=file.path(out,'clump_stderr.log'))
  if(status!=0) stop('PLINK clumping failed; see clump log')
  ivs <- x[SNP %in% fread(paste0(prefix,'.clumped'))$SNP]
}
fwrite(ivs, file.path(out,'cis_instruments.csv'))

read_skull <- function(t) {
  fread(file.path(root,'02_data/skull_cis',protein,paste0(t,'.tsv.gz')))
}
mr_data <- function(d, trait, type) {
  d <- copy(d)
  d[, `:=`(P=10^(-pmin(LOG10P,300)), TRAIT=trait)]
  format_data(as.data.frame(d), type=type, snp_col='SNP', phenotype_col='TRAIT', id_col='TRAIT',
    beta_col='BETA', se_col='SE', effect_allele_col='A1', other_allele_col='A2',
    eaf_col='EAF', pval_col='P', samplesize_col='N', min_pval=1e-300)
}
analyse_mr <- function(y,t) {
  row <- base_row(t, 'no_cis_instrument')
  row[, n_clumped_instruments := nrow(ivs)]
  if(!nrow(ivs)) return(row)
  y <- y[SNP %in% ivs$SNP]
  if(!nrow(y)) {row$status <- 'no_matching_outcome_SNP'; return(row)}
  h <- as.data.table(harmonise_data(mr_data(ivs,protein,'exposure'), mr_data(y,t,'outcome'), action=3))
  h[, `:=`(protein=protein,skull_trait=t)]
  harmonized[[t]] <<- h
  h <- h[mr_keep==TRUE]
  n <- nrow(h)
  row$nsnp <- n
  if(!n) {row$status <- 'no_harmonized_instrument'; return(row)}
  selected <- if(n==1) 'mr_wald_ratio' else 'mr_ivw'
  if(n>=3) selected <- c(selected,'mr_weighted_median','mr_egger_regression')
  fit <- as.data.table(mr(as.data.frame(h), method_list=selected))
  fit[, critical := qnorm(.975)]
  fit[method=='MR Egger', critical:=qt(.975,nsnp-2)]
  fit[, `:=`(ci_lower=b-critical*se, ci_upper=b+critical*se,protein=protein,skull_trait=t)]
  fit[, critical:=NULL]
  fit <- add_p(fit, egger=TRUE)
  methods[[t]] <<- fit
  primary <- fit[1]
  row[, `:=`(status=if(n==1) 'single_IV_Wald' else 'ok', method=primary$method,
    b=primary$b,se=primary$se,ci_lower=primary$ci_lower,ci_upper=primary$ci_upper,
    LOG10P=primary$LOG10P,pval=primary$pval,
    mean_F=mean((h$beta.exposure/h$se.exposure)^2),min_F=min((h$beta.exposure/h$se.exposure)^2))]
  if(n>=2) {
    q <- as.data.table(mr_heterogeneity(as.data.frame(h),
      method_list=if(n>=3)c('mr_ivw','mr_egger_regression') else 'mr_ivw'))
    q[, `:=`(protein=protein,skull_trait=t,LOG10P=-pchisq(Q,Q_df,lower.tail=FALSE,log.p=TRUE)/log(10))]
    q[, Q_pval:=p_text(LOG10P)]
    heterogeneity[[t]] <<- q
  }
  if(n>=3) {
    row$I2GX <- Isq(abs(h$beta.exposure),h$se.exposure)
    p <- as.data.table(mr_pleiotropy_test(as.data.frame(h)))
    p[, `:=`(protein=protein,skull_trait=t,
      LOG10P=-(log(2)+pt(abs(egger_intercept/se),n-2,lower.tail=FALSE,log.p=TRUE))/log(10))]
    p[, pval:=p_text(LOG10P)]
    pleiotropy[[t]] <<- p
    l <- as.data.table(mr_leaveoneout(as.data.frame(h)))
    l[, p:=NULL]
    l[, `:=`(protein=protein,skull_trait=t)]
    loo[[t]] <<- add_p(l)
  }
  row
}

dataset <- function(d,sd) list(beta=d$BETA,varbeta=d$SE^2,snp=d$SNP,position=d$BP,
  type='quant',N=median(d$N),sdY=sd)
analyse_coloc <- function(y,t) {
  z <- merge(x,y,by=c('CHR','BP','SNP'),suffixes=c('.protein','.skull'))
  z <- z[(A1.protein==A1.skull & A2.protein==A2.skull) |
         (A1.protein==A2.skull & A2.protein==A1.skull)]
  row <- coloc_base(t,'completed')
  row[, `:=`(n_protein=nrow(x),n_skull=nrow(y),n_snps=nrow(z),
    overlap_protein=nrow(z)/nrow(x),overlap_skull=nrow(z)/nrow(y),
    protein_lead=x$SNP[which.max(x$LOG10P)],
    skull_lead=if(nrow(y))y$SNP[which.max(y$LOG10P)] else NA_character_,
    protein_max_log10p=if(nrow(x))max(x$LOG10P) else NA_real_,
    skull_max_log10p=if(nrow(y))max(y$LOG10P) else NA_real_)]
  if(nrow(z)<2) {row$status <- 'fewer_than_two_common_snps'; return(row)}
  row[, `:=`(overlap_pass=pmin(overlap_protein,overlap_skull)>=.5,
    protein_lead_retained=protein_lead %in% z$SNP,
    skull_lead_retained=skull_lead %in% z$SNP,
    common_protein_max_log10p=max(z$LOG10P.protein),common_skull_max_log10p=max(z$LOG10P.skull))]
  a <- x[match(z$SNP,SNP)]
  b <- y[match(z$SNP,SNP)]
  fits <- lapply(priors,function(pr) coloc.abf(dataset(a,reg$sdY),
    dataset(b,meta[trait==t,sdY]),p1=1e-4,p2=1e-4,p12=pr))
  default <- fits[[2]]
  saveRDS(default,file.path(out,paste0(t,'_coloc.rds')),compress='gzip')
  s <- as.data.table(default$results)
  setorder(s,-SNP.PP.H4)
  s[, `:=`(protein=protein,skull_trait=t,in_credible_set_95=shift(cumsum(SNP.PP.H4),fill=0)<.95)]
  posteriors[[t]] <<- s
  rbindlist(lapply(seq_along(priors),function(i) {
    p <- fits[[i]]$summary[paste0('PP.H',0:4,'.abf')]
    d <- cbind(copy(row),as.data.table(as.list(setNames(p,paste0('PPH',0:4)))))
    d[, `:=`(p1=fits[[i]]$priors['p1'],p2=fits[[i]]$priors['p2'],
      p12=fits[[i]]$priors['p12'],requested_p12=priors[i],H4_given_H3_H4=PPH4/(PPH3+PPH4),
      top_shared_SNP=s$snp[1],top_SNP_PP_H4=s$SNP.PP.H4[1],n_credible_set_95=sum(s$in_credible_set_95),
      status=if(row$overlap_pass)'completed' else 'low_overlap')]
    d[, supported_pph4_0_8:=PPH4>.8 & overlap_pass & protein_lead_retained]
    d
  }))
}

for(t in meta$trait) {
  cat(protein,t,format(Sys.time()),'\n')
  y <- read_skull(t)
  main[[t]] <- tryCatch(analyse_mr(y,t),error=function(e)
    base_row(t,paste('error',conditionMessage(e),sep=': ')))
  coloc_results[[t]] <- tryCatch(analyse_coloc(y,t),error=function(e)
    coloc_base(t,paste('error',conditionMessage(e),sep=': ')))
}
save_parts()
cat(protein,' finished ',format(Sys.time()),'\n')

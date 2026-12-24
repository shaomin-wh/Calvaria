#!/usr/bin/env Rscript
.libPaths(c(file.path(Sys.getenv("SKULL_PROJECT", getwd()), "software/R_library"),.libPaths()))
suppressPackageStartupMessages({library(TwoSampleMR);library(data.table)})
setDTthreads(1)
root <- file.path(Sys.getenv("SKULL_PROJECT", getwd()), "gwas/12_disease_expansion")
meta <- fread(file.path(root,'02_data/metadata/analysis_traits.csv'))
ext <- fread(file.path(root,'02_data/metadata/external_traits.csv'))[status=='download_ready']
task_index <- as.integer(commandArgs(TRUE)[1])
set.seed(20261130+task_index)
all_skulls <- meta[source=='skull',trait]
e <- ext$trait[(task_index-1) %/% length(all_skulls)+1]
skulls <- all_skulls[(task_index-1) %% length(all_skulls)+1]
main <- list(); methods <- list(); harmonized <- list(); heterogeneity <- list(); pleiotropy <- list(); loo <- list()
readtab <- function(folder,t) fread(file.path(root,'02_data',folder,paste0(t,'.tsv')))
make_data <- function(x,t,type) {
 x <- as.data.frame(x);x$TRAIT <- t
 format_data(x,type=type,snp_col='SNP',phenotype_col='TRAIT',id_col='TRAIT',beta_col='BETA',se_col='SE',effect_allele_col='A1',other_allele_col='A2',eaf_col='EAF',pval_col='P',samplesize_col='N',min_pval=1e-300)
}
analyse <- function(exposure,outcome,s,e,direction,key) {
 basic <- data.table(skull_trait=s,external_trait=e,direction=direction,exposure=exposure,outcome=outcome,status='no_instrument',nsnp=0L,b=NA_real_,se=NA_real_,ci_lower=NA_real_,ci_upper=NA_real_,pval=NA_real_,method=NA_character_,mean_F=NA_real_,min_F=NA_real_,I2GX=NA_real_)
 a <- readtab('instruments',exposure)
 if(!nrow(a)) return(basic)
 b <- readtab('mr_pairs',outcome)[SNP %in% a$SNP]
 if(!nrow(b)) {basic$status<-'no_matching_outcome_SNP';return(basic)}
 h <- as.data.table(harmonise_data(make_data(a,exposure,'exposure'),make_data(b,outcome,'outcome'),action=3))
 h[,`:=`(skull_trait=s,external_trait=e,direction=direction)];harmonized[[key]] <<- h
 h <- h[mr_keep==TRUE];n <- nrow(h);basic$nsnp<-n
 if(!n) {basic$status<-'no_harmonized_instrument';return(basic)}
 names <- if(n==1) 'mr_wald_ratio' else 'mr_ivw'
 if(n>=3) names<-c(names,'mr_weighted_median','mr_egger_regression')
 fit <- as.data.table(mr(as.data.frame(h),method_list=names))
 fit[,critical:=qnorm(.975)];fit[method=='MR Egger',critical:=qt(.975,nsnp-2)]
 fit[,`:=`(skull_trait=s,external_trait=e,direction=direction,ci_lower=b-critical*se,ci_upper=b+critical*se)];fit[,critical:=NULL]
 methods[[key]] <<- fit;primary <- fit[1]
 basic[,`:=`(status=if(n==1)'single_IV_Wald' else 'ok',b=primary$b,se=primary$se,ci_lower=primary$ci_lower,ci_upper=primary$ci_upper,pval=primary$pval,method=primary$method,mean_F=mean((h$beta.exposure/h$se.exposure)^2),min_F=min((h$beta.exposure/h$se.exposure)^2))]
 if(!is.finite(basic$b) || !is.finite(basic$se)) basic$status <- 'not_estimable'
 if(n>=3) {
   basic$I2GX <- Isq(abs(h$beta.exposure),h$se.exposure)
   pleio<-as.data.table(mr_pleiotropy_test(as.data.frame(h)));pleio[,`:=`(skull_trait=s,external_trait=e,direction=direction)];pleiotropy[[key]]<<-pleio
   leave<-as.data.table(mr_leaveoneout(as.data.frame(h)));leave[,`:=`(skull_trait=s,external_trait=e,direction=direction)];loo[[key]]<<-leave
 }
 if(n>=2) {
   het<-as.data.table(mr_heterogeneity(as.data.frame(h),method_list=if(n>=3)c('mr_ivw','mr_egger_regression') else 'mr_ivw'))
   het[,`:=`(skull_trait=s,external_trait=e,direction=direction)];heterogeneity[[key]]<<-het
 }
 basic
}
for(s in skulls) for(direction in c('skull_to_external','external_to_skull')) {
 exposure <- if(direction=='skull_to_external') s else e
 outcome <- if(direction=='skull_to_external') e else s
 key <- paste(exposure,outcome,sep='__');cat(format(Sys.time()),key,'\n')
 main[[key]] <- tryCatch(analyse(exposure,outcome,s,e,direction,key),error=function(err) data.table(skull_trait=s,external_trait=e,direction=direction,exposure=exposure,outcome=outcome,status=paste('error',conditionMessage(err),sep=': '),nsnp=NA_integer_,b=NA_real_,se=NA_real_,ci_lower=NA_real_,ci_upper=NA_real_,pval=NA_real_))
}

parts <- file.path(root,'03_results/03_supplementary/mr_parts')
dir.create(parts,recursive=TRUE,showWarnings=FALSE)
save <- function(x,name) {
 file<-file.path(parts,paste0(e,'__',skulls,'_',name,'.csv'))
 fwrite(rbindlist(x,fill=TRUE),file,na='NA')
}
save(main,'MR');save(methods,'MR_methods');save(harmonized,'harmonized');save(heterogeneity,'heterogeneity');save(pleiotropy,'pleiotropy');save(loo,'leave_one_out')

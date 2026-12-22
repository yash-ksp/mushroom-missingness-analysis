# --- group_comparison.R ---
# Combine your baseline CV predictions with your teammate's file.
# Expected columns: model, imputation, fold, row_in_fold, actual,
# probability_poisonous, predicted. Use 'LASSO' as model name for partner.
compare_group <- function(partner_file='lasso_cv_predictions.csv') {
  fields <- c('model','imputation','fold','row_in_fold','actual','probability_poisonous','predicted')
  tree <- read.csv(file.path(out_dir,'cv_predictions.csv'))
  partner <- read.csv(partner_file)
  stopifnot(all(fields %in% names(partner)))
  d <- rbind(tree[fields],partner[fields])
  stopifnot(all(d$actual %in% c('e','p')),all(is.finite(d$probability_poisonous)),all(d$probability_poisonous>=0 & d$probability_poisonous<=1),all(d$predicted==ifelse(d$probability_poisonous>=.5,'p','e')))
  combos <- split(d,interaction(d$model,d$imputation,drop=TRUE))
  stopifnot(length(combos)==6)
  for (v in combos) {
    stopifnot(setequal(v$fold,1:5),!anyDuplicated(v[c('fold','row_in_fold')]))
    for (f in 1:5) {
      u <- v[v$fold==f,]; u <- u[order(u$row_in_fold),]
      labels <- read_data(paste0('fold_',f),u$imputation[1],'test')$poisonous
      stopifnot(identical(as.integer(u$row_in_fold),seq_along(labels)),identical(u$actual,labels))
    }
  }
  out <- 'group_results'; dir.create(out,showWarnings=FALSE)
  measures <- c('accuracy','roc_auc','sensitivity','specificity')
  fold_results <- do.call(rbind,lapply(combos,function(v) do.call(rbind,lapply(split(v,v$fold),function(w) data.frame(model=w$model[1],imputation=w$imputation[1],fold=w$fold[1],as.list(metrics(factor(w$actual,levels=c('e','p')),w$probability_poisonous)))))))
  summary <- do.call(rbind,lapply(split(fold_results,interaction(fold_results$model,fold_results$imputation,drop=TRUE)),function(v) {
    a <- setNames(lapply(v[measures],mean),paste0('mean_',measures)); b <- setNames(lapply(v[measures],sd),paste0('sd_',measures))
    data.frame(model=v$model[1],imputation=v$imputation[1],a,b)
  }))
  summary <- summary[order(-summary$mean_roc_auc),]
  write.csv(summary,file.path(out,'cv_comparison.csv'),row.names=FALSE)
  write.csv(fold_results,file.path(out,'cv_metrics.csv'),row.names=FALSE)
  write.csv(d,file.path(out,'cv_predictions.csv'),row.names=FALSE)
  rocs <- lapply(combos,function(v) get_roc(v$actual,v$probability_poisonous))
  colors <- c('#0072B2','#D55E00','#009E73','#CC79A7','#E69F00','#000000')
  png(file.path(out,'cv_roc_curves.png'),width=1500,height=1200,res=150)
  plot(rocs[[1]],legacy.axes=TRUE,col=colors[1],lwd=2,main='Six configurations: out-of-fold ROC curves')
  for(i in 2:6) plot(rocs[[i]],add=TRUE,col=colors[i],lwd=2)
  legend('bottomright',legend=paste0(names(rocs),' (',sprintf('%.4f',vapply(rocs,function(r) as.numeric(pROC::auc(r)),numeric(1))),')'),col=colors,lwd=2,bty='n',cex=.8)
  dev.off()
  png(file.path(out,'cv_confusion_matrices.png'),width=2000,height=1800,res=150)
  par(mfrow=c(3,2),mar=c(5,5,3,1)); for(v in combos) plot_cm(confusion_counts(v),paste(v$model[1],v$imputation[1])); dev.off()
  write.csv(do.call(rbind,lapply(combos,function(v) data.frame(model=v$model[1],imputation=v$imputation[1],as.data.frame(confusion_counts(v))))),file.path(out,'cv_confusion_matrices.csv'),row.names=FALSE)
  print(summary,row.names=FALSE); invisible(summary)
}
